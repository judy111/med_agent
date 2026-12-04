"""按保留策略清理记忆访问审计日志（Phase 4）。

只清理 ``memory_access_log``，不自动删除临床记忆条目：
诊断/过敏/用药属于临床事实，过期或删除必须走医生裁决。

运行：
    uv sync --extra postgres
    uv run python scripts/purge_memory.py --dry-run
    uv run python scripts/purge_memory.py
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from med_agent.config import get_settings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清理过期的记忆访问审计日志")
    parser.add_argument("--dsn", default=None, help="PostgreSQL 连接串，默认 MEMORY_DB_URL")
    parser.add_argument("--tenant", default=None, help="租户 ID，默认 MEMORY_TENANT_ID")
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="保留天数，默认 MEMORY_TTL_DAYS；<=0 表示不清理",
    )
    parser.add_argument("--dry-run", action="store_true", help="只统计，不删除")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = get_settings()
    dsn = args.dsn or settings.memory_db_url
    tenant = args.tenant or settings.memory_tenant_id
    days = settings.memory_ttl_days if args.days is None else args.days

    if not dsn:
        print("缺少 MEMORY_DB_URL（或 --dsn）")
        return 1
    if days <= 0:
        print("保留天数 <= 0，未配置清理策略，退出")
        return 0

    with psycopg.connect(dsn) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant,))
        count = conn.execute(
            """
            SELECT count(*)
            FROM memory_access_log
            WHERE tenant_id = %s
              AND created_at < now() - make_interval(days => %s)
            """,
            (tenant, days),
        ).fetchone()[0]

        if args.dry_run:
            print(f"[dry-run] 租户 {tenant}：将清理 {count} 条超过 {days} 天的访问日志")
            return 0

        deleted = conn.execute(
            """
            DELETE FROM memory_access_log
            WHERE tenant_id = %s
              AND created_at < now() - make_interval(days => %s)
            """,
            (tenant, days),
        ).rowcount

    print(f"租户 {tenant}：已清理 {deleted} 条超过 {days} 天的访问日志")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
