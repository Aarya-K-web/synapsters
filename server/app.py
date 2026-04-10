"""
FastAPI server — exposes OpenEnv HTTP interface:
  POST /reset
  POST /step
  GET  /state
  GET  /health
"""

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from meeting_notes_env import (
    ActionItem,
    MeetingNotesAction,
    MeetingNotesEnv,
    TASK_NAMES,
)

app = FastAPI(
    title="Meeting Notes RL Environment",
    description=(
        "OpenEnv-compatible environment for training and evaluating AI agents "
        "on real-world meeting notes tasks: action item extraction, summarization, "
        "and follow-up email drafting."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global env instance (one per server process — fine for sequential evaluation)
_env: Optional[MeetingNotesEnv] = None


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_name: str = "action_item_extraction"
    seed: Optional[int] = None

class StepRequest(BaseModel):
    action_items: Optional[list] = None
    tldr: Optional[str] = None
    decisions: Optional[list] = None
    topics: Optional[list] = None
    subject: Optional[str] = None
    body: Optional[str] = None

class ResetResponse(BaseModel):
    observation: Dict[str, Any]
    done: bool = False

class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset", response_model=ResetResponse)
def reset(req: ResetRequest = ResetRequest()):
    global _env
    task = req.task_name if req.task_name in TASK_NAMES else "action_item_extraction"
    _env = MeetingNotesEnv(task_name=task, seed=req.seed)
    obs = _env.reset()
    return ResetResponse(observation=obs.model_dump(), done=False)


@app.post("/step", response_model=StepResponse)
def step(req: StepRequest):
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")

    # Parse action_items if present
    action_items = None
    if req.action_items is not None:
        action_items = [
            ActionItem(**item) if isinstance(item, dict) else item
            for item in req.action_items
        ]

    action = MeetingNotesAction(
        action_items=action_items,
        tldr=req.tldr,
        decisions=req.decisions,
        topics=req.topics,
        subject=req.subject,
        body=req.body,
    )

    obs, reward, done, info = _env.step(action)
    return StepResponse(
        observation=obs.model_dump(),
        reward=reward,
        done=done,
        info=info,
    )


@app.get("/state")
def state():
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    return _env.state()


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "name": "action_item_extraction",
                "difficulty": "easy",
                "description": "Extract all action items (owner, task, deadline) from a meeting transcript.",
            },
            {
                "name": "meeting_summarization",
                "difficulty": "medium",
                "description": "Produce a structured summary: TL;DR, decisions, and topics discussed.",
            },
            {
                "name": "followup_email_draft",
                "difficulty": "hard",
                "description": "Draft a professional follow-up email covering all action items and decisions.",
            },
        ]
    }


def main(host: str = "0.0.0.0", port: int = 7860):
    import uvicorn
    p = int(os.getenv("PORT", port))
    uvicorn.run("server.app:app", host=host, port=p, reload=False)

if __name__ == "__main__":
    main()
