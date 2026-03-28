"""
Inference Script — Email Triage OpenEnv Baseline
=================================================
MANDATORY env variables:
    API_BASE_URL   — LLM endpoint  (default: https://router.huggingface.co/v1)
    MODEL_NAME     — model identifier
    HF_TOKEN       — Hugging Face / API key

Run:
    python inference.py

The script starts the FastAPI server in-process, runs the agent on all 3 tasks,
and prints a reproducible score report.
"""

import os
import json
import time
import threading
import uvicorn
from openai import OpenAI

# ── Config ───────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "hf_placeholder")
MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")

MAX_STEPS    = 20          # max steps per task during inference
TEMPERATURE  = 0.1
MAX_TOKENS   = 512

client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

# ── Start server in background thread ────────────────────────────────────────
SERVER_STARTED = False
SERVER_URL     = "http://127.0.0.1:7860"

def start_server():
    from main import app
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="error")

def ensure_server():
    global SERVER_STARTED
    if not SERVER_STARTED:
        t = threading.Thread(target=start_server, daemon=True)
        t.start()
        time.sleep(2)          # wait for server to boot
        SERVER_STARTED = True

# ── HTTP helpers (use requests to talk to the local server) ──────────────────
import requests

def api_reset(task_id: str) -> dict:
    r = requests.post(f"{SERVER_URL}/reset", json={"task_id": task_id}, timeout=10)
    r.raise_for_status()
    return r.json()

def api_step(action: dict) -> dict:
    r = requests.post(f"{SERVER_URL}/step", json={"action": action}, timeout=10)
    r.raise_for_status()
    return r.json()

def api_grade() -> dict:
    r = requests.post(f"{SERVER_URL}/grade", timeout=10)
    r.raise_for_status()
    return r.json()

def api_state() -> dict:
    r = requests.get(f"{SERVER_URL}/state", timeout=10)
    r.raise_for_status()
    return r.json()

# ── Agent system prompt ───────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert email triage assistant. You manage a business inbox.

Your job is to process each email by taking ONE action per response using ONLY this JSON format:

{
  "action_type": "<label|reply|archive|escalate|route|noop>",
  "email_id": "<email id>",
  "label": "<urgent|high|normal|low|spam>",           (only for label actions)
  "reply_text": "<reply message>",                     (only for reply actions, min 20 chars)
  "route_to": "<devops|legal|engineering|management>", (only for route actions)
  "reason": "<brief reason>"
}

Priority guidelines:
- urgent: production outages, security incidents, angry customers threatening to leave, regulatory deadlines
- high: important business matters needing same-day response
- normal: internal communications, routine requests
- low: newsletters, non-urgent updates
- spam: marketing emails, unsolicited offers

Escalate: regulatory compliance emails, critical outages affecting partners.
Route to the right department based on content.
Reply to emails where the sender explicitly needs a response.

Respond with ONLY the JSON. No explanation, no markdown fences."""


def build_user_message(observation: dict, task_id: str) -> str:
    emails = observation.get("observation", {}).get("emails", [])
    if not emails:
        emails = observation.get("emails", [])

    email_lines = []
    for i, e in enumerate(emails, 1):
        email_lines.append(
            f"[{i}] ID: {e['id']}\n"
            f"    From: {e['sender']}\n"
            f"    Subject: {e['subject']}\n"
            f"    Body: {e['body'][:300]}"
            + (" [HAS ATTACHMENT]" if e.get("has_attachment") else "")
        )

    emails_text = "\n\n".join(email_lines)
    step = observation.get("observation", {}).get("step", observation.get("step", "?"))

    return (
        f"Task: {task_id} | Step: {step}\n\n"
        f"INBOX:\n{emails_text}\n\n"
        "Process the NEXT unhandled email with a single JSON action."
    )


def run_agent_on_task(task_id: str) -> dict:
    """Run the LLM agent on a single task and return the grade result."""
    print(f"\n{'='*55}")
    print(f"  Task: {task_id}")
    print(f"{'='*55}")

    obs_response = api_reset(task_id)
    history = []
    done = False
    step = 0

    # Track which emails have been handled
    handled_emails = set()
    all_email_ids = [e["id"] for e in obs_response["observation"]["emails"]]

    while not done and step < MAX_STEPS:
        step += 1

        # Find next unhandled email
        unhandled = [eid for eid in all_email_ids if eid not in handled_emails]
        if not unhandled:
            print("  All emails handled.")
            break

        # Build prompt with current observation
        state = api_state()
        user_msg = (
            f"Task: {task_id} | Step: {step}\n\n"
            f"INBOX ({len(unhandled)} emails remaining):\n"
        )

        # Show all emails concisely
        for e in obs_response["observation"]["emails"]:
            if e["id"] in unhandled:
                user_msg += (
                    f"\n[{e['id']}]\n"
                    f"From: {e['sender']}\n"
                    f"Subject: {e['subject']}\n"
                    f"Body: {e['body'][:250]}"
                    + (" [HAS ATTACHMENT]" if e.get("has_attachment") else "")
                    + "\n"
                )

        user_msg += f"\nProcess email ID: {unhandled[0]}"

        history.append({"role": "user", "content": user_msg})

        # Call LLM
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history[-6:],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            raw = response.choices[0].message.content.strip()
        except Exception as ex:
            print(f"  LLM error at step {step}: {ex}")
            raw = json.dumps({"action_type": "noop"})

        # Parse JSON action
        try:
            # Strip markdown fences if present
            clean = raw.strip()
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            action = json.loads(clean.strip())
        except Exception:
            action = {"action_type": "noop"}

        print(f"  Step {step:02d} | {action.get('action_type','?'):8s} | "
              f"{action.get('email_id','—'):10s} | "
              f"{action.get('label') or action.get('route_to') or action.get('reply_text','')[:30]}")

        history.append({"role": "assistant", "content": raw})

        # Take step
        step_result = api_step(action)
        reward = step_result.get("reward", {}).get("value", 0)
        done = step_result.get("done", False)

        # Mark this email as handled if a real action was taken
        eid = action.get("email_id")
        if eid and action.get("action_type") != "noop":
            handled_emails.add(eid)

    # Grade
    grade = api_grade()
    print(f"\n  Final score: {grade['final_score']:.3f}")
    print(f"  Breakdown:   {grade['breakdown']}")
    print(f"  {grade['message']}")
    return grade


def main():
    ensure_server()
    print("\n" + "="*55)
    print("  Email Triage OpenEnv — Baseline Inference")
    print(f"  Model: {MODEL_NAME}")
    print("="*55)

    results = {}
    for task_id in ["task1", "task2", "task3"]:
        results[task_id] = run_agent_on_task(task_id)

    print("\n" + "="*55)
    print("  FINAL SCORES")
    print("="*55)
    total = 0.0
    for task_id, result in results.items():
        score = result["final_score"]
        total += score
        print(f"  {task_id}: {score:.3f}")
    avg = total / len(results)
    print(f"\n  Average score: {avg:.3f}")
    print("="*55)

    return results


if __name__ == "__main__":
    main()
