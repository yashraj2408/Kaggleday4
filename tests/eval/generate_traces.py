"""Run the agent over the eval dataset, auto-respond to HITL, write traces."""

import asyncio
import json
import os
import sys

from dotenv import load_dotenv
from google.adk.runners import InMemoryRunner
from google.genai import types

load_dotenv()
os.environ.setdefault("OTEL_TO_CLOUD", "false")

DATASET_PATH = "tests/eval/datasets/basic-dataset.json"
OUTPUT_PATH = "artifacts/traces/generated_traces.json"


def _serialize_event(event) -> dict:
    raw = event.model_dump(mode="python")
    out = {}
    if raw.get("author"):
        out["author"] = raw["author"]
    if raw.get("content") and raw["content"].get("parts"):
        out["content"] = raw["content"]
        if "role" not in out["content"]:
            out["content"]["role"] = "model"
    elif raw.get("output") is not None:
        out["content"] = {
            "role": "model",
            "parts": [{"text": json.dumps(raw["output"], indent=2)}],
        }
    else:
        return None
    actions = raw.get("actions") or {}
    if actions.get("state_delta"):
        out["actions"] = {"state_delta": actions["state_delta"]}
    if actions.get("route"):
        out.setdefault("actions", {})["route"] = actions["route"]
    if raw.get("long_running_tool_ids"):
        out["long_running_tool_ids"] = raw["long_running_tool_ids"]
    node_info = raw.get("node_info") or {}
    if node_info.get("path"):
        out["node_path"] = node_info["path"]
    if raw.get("invocation_id"):
        out["invocation_id"] = raw["invocation_id"]
    return out


def _is_hitl(event) -> bool:
    tools = (
        event.long_running_tool_ids
        if hasattr(event, "long_running_tool_ids")
        else []
    )
    return bool(tools and "approval_decision" in tools)


def _should_reject(events: list) -> bool:
    for e in events:
        try:
            raw = e.model_dump(mode="python")
            sd = (raw.get("actions") or {}).get("state_delta") or {}
            if sd.get("security_event"):
                return True
        except Exception:
            pass
    return False


def _serialize_turn_events(events: list) -> list[dict]:
    serialized = []
    for e in events:
        s = _serialize_event(e)
        if s is not None:
            serialized.append(s)
    return serialized


async def run_one_case(case: dict, runner: InMemoryRunner) -> dict:
    case_id = case["eval_case_id"]
    prompt = case["prompt"]
    user_text = prompt["parts"][0]["text"]

    session = await runner.session_service.create_session(
        app_name="app", user_id="eval"
    )

    all_events: list = []
    msg = types.Content(
        role="user", parts=[types.Part.from_text(text=user_text)]
    )

    async for event in runner.run_async(
        user_id="eval", session_id=session.id, new_message=msg
    ):
        all_events.append(event)
        if _is_hitl(event):
            reject = _should_reject(all_events)
            decision = "REJECT security threat" if reject else "APPROVE"
            resume_msg = types.Content(
                role="user",
                parts=[types.Part.from_text(text=decision)],
            )
            async for ev2 in runner.run_async(
                user_id="eval",
                session_id=session.id,
                new_message=resume_msg,
            ):
                all_events.append(ev2)

    trace_events = _serialize_turn_events(all_events)

    return {
        "eval_case_id": case_id,
        "prompt": prompt,
        "agent_data": {
            "agents": {
                "expense_approval_agent": {
                    "agent_id": "expense_approval_agent",
                    "instruction": (
                        "Ambient expense-approval workflow. Routes expenses "
                        "through PII scrubbing, injection detection, LLM risk "
                        "review, and human approval."
                    ),
                }
            },
            "turns": [
                {
                    "turn_index": 0,
                    "events": trace_events,
                }
            ],
        },
    }


async def main():
    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    from app import app as adk_app

    runner = InMemoryRunner(app=adk_app)

    results = []
    for case in dataset["eval_cases"]:
        print(f"  [{case['eval_case_id']}] running...", end="", flush=True)
        trace = await run_one_case(case, runner)
        results.append(trace)
        print(" done", flush=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump({"eval_cases": results}, f, indent=2)
    print(f"\nWrote {len(results)} traces to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
