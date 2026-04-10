"""
Inference Script — Meeting Notes RL Environment
================================================
Runs an LLM agent against all 3 tasks and emits mandatory stdout logs.

Env vars:
  API_BASE_URL   LLM endpoint  (default: HF router)
  MODEL_NAME     Model ID      (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       API key
  MEETING_NOTES_TASK   Override single task (optional)
  ENV_BASE_URL   Meeting Notes server URL (default: http://localhost:7860)
"""

import json
import os
import textwrap
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
BENCHMARK    = "meeting_notes_env"
MAX_STEPS    = 3
SUCCESS_THRESHOLD = 0.5

TASKS = [
    "action_item_extraction",
    "meeting_summarization",
    "followup_email_draft",
]

# ---------------------------------------------------------------------------
# Logging helpers  (mandatory format)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={err}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    r_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={r_str}", flush=True)


# ---------------------------------------------------------------------------
# Environment HTTP helpers
# ---------------------------------------------------------------------------

def env_reset(task_name: str, seed: int = 42) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/reset", json={"task_name": task_name, "seed": seed}, timeout=30)
    resp.raise_for_status()
    return resp.json()

def env_step(action_payload: dict) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/step", json=action_payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# System prompts per task
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "action_item_extraction": textwrap.dedent("""
        You are a meeting assistant. Your job is to extract every action item from a meeting transcript.
        Each action item must have:
          - owner: the person responsible
          - task: what they need to do (concise but complete)
          - deadline: when it must be done

        Respond ONLY with a valid JSON object in this exact format — no markdown fences, no extra text:
        {
          "action_items": [
            {"owner": "Name", "task": "description", "deadline": "when"},
            ...
          ]
        }
    """).strip(),

    "meeting_summarization": textwrap.dedent("""
        You are a meeting assistant. Your job is to summarize a meeting transcript.
        Produce:
          - tldr: 1-2 sentences capturing the meeting's main purpose and outcome
          - decisions: list of concrete decisions made (not action items)
          - topics: list of topics discussed

        Respond ONLY with a valid JSON object — no markdown fences, no extra text:
        {
          "tldr": "...",
          "decisions": ["...", "..."],
          "topics": ["...", "..."]
        }
    """).strip(),

    "followup_email_draft": textwrap.dedent("""
        You are a professional executive assistant. Draft a follow-up email to all meeting attendees.
        The email must:
          - Have a specific, descriptive subject line (not just "Meeting Notes")
          - Open with a brief greeting
          - List every action item with owner and deadline
          - Summarise key decisions made
          - Close professionally
          - Be 80-250 words total in the body

        Respond ONLY with a valid JSON object — no markdown fences, no extra text:
        {
          "subject": "...",
          "body": "..."
        }
    """).strip(),
}


# ---------------------------------------------------------------------------
# Agent logic
# ---------------------------------------------------------------------------

def build_user_prompt(task_name: str, obs: dict, step: int, last_reward: float) -> str:
    transcript = obs.get("transcript", "")
    feedback   = obs.get("feedback", "")
    gold_summary = obs.get("gold_summary")

    parts = [f"MEETING TRANSCRIPT:\n{transcript}"]

    if task_name == "followup_email_draft" and gold_summary:
        parts.append(f"\nMEETING SUMMARY (use this as reference):\n{json.dumps(gold_summary, indent=2)}")

    if step > 1 and feedback:
        parts.append(f"\nPREVIOUS ATTEMPT FEEDBACK (last reward={last_reward:.2f}):\n{feedback}")
        parts.append("Please improve your answer based on the feedback above.")

    return "\n".join(parts)


def call_llm(client: OpenAI, task_name: str, obs: dict, step: int, last_reward: float) -> dict:
    user_prompt = build_user_prompt(task_name, obs, step, last_reward)
    system_prompt = SYSTEM_PROMPTS[task_name]

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=800,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()
        # Strip markdown fences if model added them
        raw = raw.strip("```json").strip("```").strip()
        return json.loads(raw)
    except Exception as exc:
        print(f"[DEBUG] LLM/parse error: {exc}", flush=True)
        return {}


def run_task(client: OpenAI, task_name: str) -> None:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    last_error = None

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_result = env_reset(task_name, seed=42)
        obs = reset_result["observation"]
        done = reset_result.get("done", False)
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            parsed = call_llm(client, task_name, obs, step, last_reward)

            # Build action payload from parsed JSON
            action_payload = {}
            if task_name == "action_item_extraction":
                action_payload["action_items"] = parsed.get("action_items", [])
            elif task_name == "meeting_summarization":
                action_payload["tldr"]      = parsed.get("tldr", "")
                action_payload["decisions"] = parsed.get("decisions", [])
                action_payload["topics"]    = parsed.get("topics",    [])
            elif task_name == "followup_email_draft":
                action_payload["subject"] = parsed.get("subject", "")
                action_payload["body"]    = parsed.get("body",    "")

            try:
                step_result = env_step(action_payload)
                reward  = step_result.get("reward", 0.0)
                done    = step_result.get("done",   False)
                obs     = step_result.get("observation", obs)
                info    = step_result.get("info", {})
                last_error = None
            except Exception as e:
                reward = 0.0
                done   = True
                last_error = str(e)
                print(f"[DEBUG] env_step error: {e}", flush=True)

            rewards.append(reward)
            steps_taken = step
            last_reward = reward

            action_str = json.dumps(action_payload)[:120].replace("\n", " ")
            log_step(step=step, action=action_str, reward=reward, done=done, error=last_error)

            if done:
                break

        score   = max(rewards) if rewards else 0.0  # best attempt score
        success = score >= SUCCESS_THRESHOLD

    except Exception as outer_exc:
        print(f"[DEBUG] Task run error: {outer_exc}", flush=True)
        last_error = str(outer_exc)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    task_override = os.getenv("MEETING_NOTES_TASK")
    tasks_to_run  = [task_override] if task_override else TASKS

    for task_name in tasks_to_run:
        run_task(client, task_name)
        print("", flush=True)  # blank line between tasks


if __name__ == "__main__":
    main()
