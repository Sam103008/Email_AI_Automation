"""
OpenEnv typed models — Observation, Action, Reward
All models are Pydantic v2 compatible.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class Email(BaseModel):
    id: str
    sender: str
    subject: str
    body: str
    received_at: str
    has_attachment: bool = False
    thread_id: Optional[str] = None


class Observation(BaseModel):
    task_id: str
    step: int
    emails: List[Email]
    inbox_size: int
    done: bool = False
    message: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    action_type: Literal[
        "label",        # assign priority label to an email
        "reply",        # draft a reply to an email
        "archive",      # archive / dismiss an email
        "escalate",     # escalate email to a human
        "route",        # route email to a department
        "noop",         # do nothing
    ]
    email_id: Optional[str] = None
    label: Optional[Literal["urgent", "high", "normal", "low", "spam"]] = None
    reply_text: Optional[str] = None
    route_to: Optional[str] = None
    reason: Optional[str] = None


class Reward(BaseModel):
    value: float = Field(ge=-1.0, le=1.0)   # negative allowed for intermediate penalty signals
    breakdown: Dict[str, float] = Field(default_factory=dict)
    message: str = ""


class StepResult(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class TaskInfo(BaseModel):
    task_id: str
    name: str
    description: str
    difficulty: Literal["easy", "medium", "hard"]
    max_steps: int
    scoring_criteria: str
