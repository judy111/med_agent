"""纵向多就诊患者记忆评测（Phase 4）。

运行：
    uv run python scripts/eval_memory.py                 # 有 MEMORY_DB_URL 用外部库，否则尝试 pgserver
    uv run python scripts/eval_memory.py --backend json  # 仅评测召回/幂等/隔离
    uv run python scripts/eval_memory.py --strict        # 指标不达标时退出码 1

Postgres 模式会执行 scripts/sql/001_memory.sql 建表（pgserver 临时实例），
或直接使用 --dsn / MEMORY_DB_URL 指向的库。默认每次使用独立租户，
避免与真实数据混在一起。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from med_agent.config import get_settings
from med_agent.memory import MemoryStore
from med_agent.memory_eval import evaluate_memory_cases, load_memory_cases

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="纵向多就诊患者记忆评测")
    parser.add_argument(
        "--backend",
        choices=["auto", "json", "postgres"],
        default="auto",
        help="默认 auto：优先外部库，其次 pgserver，最后退回 JSON",
    )
    parser.add_argument("--dsn", default=None, help="PostgreSQL 连接串，默认 MEMORY_DB_URL")
    parser.add_argument("--tenant", default=None, help="评测租户，默认随机隔离租户")
    parser.add_argument("--cases", type=Path, default=None, help="数据集路径")
    parser.add_argument("--output", type=Path, default=None, help="把 JSON 报告写到文件")
    parser.add_argument("--json", action="store_true", help="只输出 JSON 报告")
    parser.add_argument("--strict", action="store_true", help="指标不达标时退出码 1")
    return parser.parse_args()


def _open_json_store():
    tmp = tempfile.TemporaryDirectory(prefix="med-memory-eval-")
    return MemoryStore(Path(tmp.name)), tmp, None, "json"


def _open_pgserver_store(tenant: str):
    try:
        import pgserver
    except ImportError:
        return None
    tmp = tempfile.TemporaryDirectory(prefix="med-memory-eval-")
    server = pgserver.get_server(Path(tmp.name) / "data", cleanup_mode="delete")
    schema = PROJECT_ROOT / "scripts" / "sql" / "001_memory.sql"
    server.psql(schema.read_text(encoding="utf-8"))
    from med_agent.postgres_memory import PostgresMemoryStore

    store = PostgresMemoryStore(
        server.get_uri(),
        tenant,
        cache_ttl_seconds=0,
    )
    return store, tmp, server, "postgres"


def _open_external_store(dsn: str, tenant: str):
    from med_agent.postgres_memory import PostgresMemoryStore

    return PostgresMemoryStore(dsn, tenant, cache_ttl_seconds=0)


def _open_store(args: argparse.Namespace, settings):
    tenant = args.tenant or f"eval-{uuid4().hex[:12]}"
    dsn = args.dsn or settings.memory_db_url
    if args.backend == "json":
        return (*_open_json_store(), tenant)
    if args.backend == "postgres":
        if dsn:
            return _open_external_store(dsn, tenant), None, None, "postgres", tenant
        opened = _open_pgserver_store(tenant)
        if opened is None:
            raise SystemExit(
                "Postgres 模式需要 --dsn/MEMORY_DB_URL，或安装 pgserver：uv sync --dev"
            )
        return (*opened, tenant)
    # auto
    if dsn:
        return _open_external_store(dsn, tenant), None, None, "postgres", tenant
    opened = _open_pgserver_store(tenant)
    if opened is not None:
        return (*opened, tenant)
    return (*_open_json_store(), tenant)


def _print_report(report: dict, backend: str, tenant: str) -> None:
    summary = report["summary"]
    print("纵向记忆评测")
    print(f"backend={backend} tenant={tenant}")
    print(f"患者 {summary['patients']} / 就诊 {summary['visits']}")
    print(
        "召回 P/R/F1："
        f"{summary['recall_precision']:.3f} / "
        f"{summary['recall_recall']:.3f} / "
        f"{summary['recall_f1']:.3f}"
        f"（TP={summary['recall_tp']}, FP={summary['recall_fp']}, "
        f"FN={summary['recall_fn']}）"
    )
    if summary["conflicts_evaluated"]:
        print(
            "冲突检出："
            f"{summary['conflicts_detected']}/{summary['conflicts_expected']} = "
            f"{summary['conflict_detection_rate']:.3f}"
            f"（误报 {summary['conflict_false_positives']}）"
        )
        print(f"医生可见覆盖：{summary['doctor_visible_coverage']:.3f}")
    else:
        print("冲突检出：当前后端不支持冲突检测，已跳过")
    print(
        "重复写入率："
        f"{summary['duplicate_write_rate']:.3f}"
        f"（重放新增 {summary['replayed_additions']} / "
        f"首轮新增 {summary['first_pass_additions']}）"
    )
    print(f"跨患者泄漏：{summary['cross_patient_leakage']}")


def _strict_failures(summary: dict) -> list[str]:
    failures: list[str] = []
    if summary["recall_f1"] < 0.99:
        failures.append(f"召回 F1 {summary['recall_f1']:.3f} < 0.99")
    if summary["duplicate_write_rate"] > 0:
        failures.append(f"重复写入率 {summary['duplicate_write_rate']:.3f} > 0")
    if summary["cross_patient_leakage"] > 0:
        failures.append(f"跨患者泄漏 {summary['cross_patient_leakage']} > 0")
    if summary["conflicts_evaluated"]:
        if (summary["conflict_detection_rate"] or 0) < 1.0:
            failures.append(
                f"冲突检出率 {summary['conflict_detection_rate']:.3f} < 1.0"
            )
        if summary["conflict_false_positives"] > 0:
            failures.append(
                f"冲突误报 {summary['conflict_false_positives']} > 0"
            )
        if (summary["doctor_visible_coverage"] or 0) < 1.0:
            failures.append(
                f"医生可见覆盖率 {summary['doctor_visible_coverage']:.3f} < 1.0"
            )
    return failures


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    store, tmp, server, backend, tenant = _open_store(args, settings)
    try:
        report = evaluate_memory_cases(load_memory_cases(args.cases), store)
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            close()
        if server is not None:
            server.cleanup()
        if tmp is not None:
            tmp.cleanup()

    if args.output:
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report, backend, tenant)

    failures = _strict_failures(report["summary"]) if args.strict else []
    if failures:
        print("严格模式失败：", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
