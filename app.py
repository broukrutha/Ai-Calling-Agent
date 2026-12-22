"""
ASGI entry point.

    python app.py                 # serves on HOST:PORT from the environment
    uvicorn app:app --reload      # development with auto-reload

Run a single process: conversation state and rate limits are kept in memory.
"""

import os

import uvicorn
from fastapi import FastAPI

from voice_agent import config
from voice_agent.server import create_app
from voice_agent.server.routes import relay

# Vercel discovers the FastAPI object statically. Keep the same routes and
# lifecycle for the local CLI, which serves the factory result directly.
app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
try:
    console = create_app()
    if os.getenv("RELAY_VOICE_TOKEN"):
        console.include_router(relay.router)
    if os.getenv("VERCEL"):
        app.mount("/", console)
    else:
        app = console
except config.ConfigError as exc:
    raise SystemExit(f"Cannot start: {exc}") from None


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        log_config=None,        # logging is configured by the application
        access_log=False,       # requests are logged once, with a request id
    )
