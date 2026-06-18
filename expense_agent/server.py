import base64
import json
import logging
import os

import uvicorn
from fastapi import FastAPI, Request
from google.adk.runners import InMemoryRunner
from google.genai import types

os.environ.setdefault("OTEL_TO_CLOUD", "false")

logger = logging.getLogger(__name__)

app = FastAPI(title="ambient-expense-agent")
runner: InMemoryRunner | None = None


@app.on_event("startup")
async def startup():
    global runner
    from app import app as adk_app

    runner = InMemoryRunner(app=adk_app)
    logger.info("ADK runner initialized (otel_to_cloud=False)")


def _normalize_subscription(sub: str) -> str:
    if "/" in sub:
        return sub.rsplit("/", 1)[-1]
    return sub


@app.post("/")
async def handle_pubsub(request: Request):
    body = await request.json()
    message = body.get("message", {})
    sub_full = body.get("subscription") or message.get("subscription") or "unknown"
    sub_short = _normalize_subscription(sub_full)
    data_b64 = message.get("data", "")
    message_id = message.get("message_id", "unknown")
    session_id = f"{sub_short}-{message_id}"
    try:
        decoded = base64.b64decode(data_b64).decode("utf-8")
        payload = json.loads(decoded)
    except Exception:
        payload = {"raw": data_b64}
    session = await runner.session_service.create_session(
        app_name="app",
        user_id=sub_short,
    )
    logger.info(
        "[%s] session=%s processing expense", sub_short, session_id
    )
    async for event in runner.run_async(
        user_id=sub_short,
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text=json.dumps(payload))],
        ),
    ):
        if event.output is not None:
            logger.info(
                "[%s] output: %s", sub_short, event.output
            )
        if event.long_running_tool_ids:
            for tool_id in event.long_running_tool_ids:
                logger.info(
                    "[%s] pending human input: interrupt=%s",
                    sub_short,
                    tool_id,
                )
    return {"status": "ok", "session_id": session_id}


def main():
    import sys

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
