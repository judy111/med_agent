"""初始化 LangGraph PostgreSQL checkpointer 表（需 DBA/管理员连接）。

用法：
    uv run python scripts/setup_checkpointer.py --dsn "$SESSION_DB_URL"
或设置 ``SESSION_DB_URL`` / ``MEMORY_DB_URL`` 后直接运行。
"""

from __future__ import annotations

import argparse
import os


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dsn",
        default=os.environ.get("SESSION_DB_URL") or os.environ.get("MEMORY_DB_URL", ""),
    )
    args = parser.parse_args()
    if not args.dsn:
        raise SystemExit("需要 --dsn 或 SESSION_DB_URL / MEMORY_DB_URL")
    import psycopg
    from psycopg.rows import dict_row

    from langgraph.checkpoint.postgres import PostgresSaver

    conn = psycopg.connect(
        args.dsn,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    )
    try:
        PostgresSaver(conn).setup()
    finally:
        conn.close()
    print("checkpointer tables ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
