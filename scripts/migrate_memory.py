"""把 JSON 患者记忆迁移到 PostgreSQL（Phase 1）。

运行：
    uv sync --extra postgres
    psql "$MEMORY_DB_URL" -f scripts/sql/001_memory.sql
    uv run python scripts/migrate_memory.py --dry-run
    uv run python scripts/migrate_memory.py

脚本可重复执行：已有条目通过唯一索引跳过，仅补充新增项。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from med_agent.config import get_settings
from med_agent.postgres_memory import PostgresMemoryStore
from med_agent.schemas.memory import PatientMemory

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JSON 患者记忆 → PostgreSQL")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="JSON 记忆目录，默认使用 MEMORY_DIR",
    )
    parser.add_argument("--dsn", default=None, help="PostgreSQL 连接串，默认 MEMORY_DB_URL")
    parser.add_argument("--tenant", default=None, help="租户 ID，默认 MEMORY_TENANT_ID")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只解析和统计，不写数据库",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    source_dir = args.source_dir or settings.memory_dir
    dsn = args.dsn or settings.memory_db_url
    tenant = args.tenant or settings.memory_tenant_id

    if not source_dir.exists():
        print(f"源目录不存在：{source_dir}")
        return 1

    files = sorted(source_dir.glob("*.json"))
    if not files:
        print(f"没有找到 JSON 记忆文件：{source_dir}")
        return 0

    store = None
    if not args.dry_run:
        if not dsn:
            print("缺少 MEMORY_DB_URL（或 --dsn），无法写入 PostgreSQL")
            return 1
        store = PostgresMemoryStore(dsn, tenant)

    total_items = 0
    total_cases = 0
    skipped = 0
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            memory = PatientMemory.model_validate(data)
        except Exception as exc:  # noqa: BLE001 - 单个损坏文件不阻断迁移
            print(f"[跳过] {path.name}: {exc}")
            skipped += 1
            continue

        if not memory.scope_id:
            print(f"[跳过] {path.name}: scope_id 为空")
            skipped += 1
            continue

        if args.dry_run:
            items = len(memory.allergies) + len(memory.diagnoses) + len(memory.medications)
            print(
                f"[dry-run] {memory.scope_id}: "
                f"{items} 条记忆 / {len(memory.case_ids[-50:])} 个 case"
            )
            total_items += items
            total_cases += len(memory.case_ids[-50:])
            continue

        assert store is not None
        result = store.import_legacy(memory.scope_id, memory)
        total_items += result["items"]
        total_cases += result["cases"]
        print(f"[导入] {memory.scope_id}: {result['items']} 条新增 / {result['cases']} 个新增 case")

    print(
        f"完成：{len(files) - skipped} 个患者，"
        f"新增 {total_items} 条记忆、{total_cases} 个 case，跳过 {skipped} 个文件"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
