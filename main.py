"""本地启动入口：uv run python main.py"""

from __future__ import annotations

import uvicorn

from med_agent.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "med_agent.api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
    )


if __name__ == "__main__":
    main()
