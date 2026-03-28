"""
FastAPI server — OpenEnv Email Triage Environment

Endpoints:
  POST /reset          — start a new episode
  POST /step           — take an action
  GET  /state          — current environment state
  GET  /tasks          — list all tasks with metadata
  POST /grade          — run task grader, get final score
  GET  /health         — health check (returns 200)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any, Dict, Optional

from env.email_env import EmailTriageEnv
from env.models import Action, Observation, Reward, StepResult

app = FastAPI(
    title="Email Triage OpenEnv",
    description=(
        "An OpenEnv-compliant environment for training AI agents to triage email inboxes. "
        "Supports 3 tasks: priority labeling (easy), triage + reply (medium), "
        "full inbox management (hard)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared environment instance (stateful — one session at a time)
env = EmailTriageEnv()


# ── Request / Response Models ────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "task1"


class ResetResponse(BaseModel):
    observation: Observation
    task_id: str
    message: str


class StepRequest(BaseModel):
    action: Action


class GradeResponse(BaseModel):
    task_id: str
    final_score: float
    breakdown: Dict[str, Any]
    message: str
    total_steps: int


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "env": "email-triage-openenv", "version": "1.0.0"}


@app.get("/")
def root():
    return {
        "name": "Email Triage OpenEnv",
        "description": "AI agent environment for email inbox management",
        "tasks": ["task1 (easy)", "task2 (medium)", "task3 (hard)"],
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/grade", "/health"],
    }


@app.post("/reset", response_model=ResetResponse)
def reset(request: ResetRequest):
    """Start a new episode for the given task."""
    try:
        observation = env.reset(task_id=request.task_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return ResetResponse(
        observation=observation,
        task_id=request.task_id,
        message=f"Episode started for {request.task_id}. "
                f"Inbox has {observation.inbox_size} emails.",
    )


@app.post("/step", response_model=StepResult)
def step(request: StepRequest):
    """Take one action in the environment."""
    try:
        result = env.step(request.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


@app.get("/state")
def state():
    """Return current environment state."""
    return env.state()


@app.get("/tasks")
def list_tasks():
    """List all available tasks with metadata."""
    tasks = EmailTriageEnv.list_tasks()
    return {"tasks": [t.model_dump() for t in tasks]}


@app.post("/grade", response_model=GradeResponse)
def grade():
    """Run the grader for the current episode and return the final score."""
    try:
        result = env.grade()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return GradeResponse(**result)
