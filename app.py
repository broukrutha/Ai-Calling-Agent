"""
ASGI entry point.

    python app.py                 # serves on HOST:PORT from the environment
    uvicorn app:app --reload      # development with auto-reload

Run a single process: conversation state and rate limits are kept in memory.
"""

import os

if os.environ.get("VERCEL") or os.environ.get("VOICE_PRACTICE") == "1":
    from fastapi import FastAPI

    from voice_agent.practice import router

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(router)
else:
    from voice_agent import config
    from voice_agent.server import create_app

    try:
        app = create_app()
    except config.ConfigError as exc:
        raise SystemExit(f"Cannot start: {exc}") from None


if __name__ == "__main__":
    import uvicorn

    from voice_agent import config

    uvicorn.run(
        "app:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        log_config=None,
        access_log=False,
    )
