"""
EmailTriageEnv — core environment implementing the OpenEnv interface.

step(action)  → StepResult
reset()       → Observation
state()       → dict
"""

from typing import Any, Dict, List, Optional
from env.models import Action, Email, Observation, Reward, StepResult, TaskInfo
from env.data import TASKS_EMAILS, TASKS_GROUND_TRUTH
from env.graders import GRADERS

TASK_META: Dict[str, TaskInfo] = {
    "task1": TaskInfo(
        task_id="task1",
        name="Priority Labeling",
        description=(
            "Label 5 emails by priority (urgent / high / normal / low / spam). "
            "Correctly identify urgent emails — production incidents and security alerts."
        ),
        difficulty="easy",
        max_steps=10,
        scoring_criteria=(
            "Fraction of correctly labeled emails, with urgent emails weighted 2×. "
            "Score range: 0.0 (all wrong) to 1.0 (all correct)."
        ),
    ),
    "task2": TaskInfo(
        task_id="task2",
        name="Triage and Reply",
        description=(
            "Label 10 emails by priority and draft replies to emails that require a response. "
            "Replies must be at least 20 characters and address the sender's concern."
        ),
        difficulty="medium",
        max_steps=25,
        scoring_criteria=(
            "0.6 × label accuracy (weighted) + 0.4 × reply coverage. "
            "Penalty of 0.05 for each unnecessary reply."
        ),
    ),
    "task3": TaskInfo(
        task_id="task3",
        name="Full Inbox Management",
        description=(
            "Manage a 15-email inbox: label by priority, route emails to the correct department "
            "(devops / legal / engineering / management), and escalate time-critical or compliance issues."
        ),
        difficulty="hard",
        max_steps=40,
        scoring_criteria=(
            "0.40 × label accuracy + 0.35 × routing accuracy + 0.25 × escalation accuracy. "
            "Critical emails (regulatory, partner outage) carry 3× weight."
        ),
    ),
}


class EmailTriageEnv:
    def __init__(self) -> None:
        self._task_id: Optional[str] = None
        self._step_count: int = 0
        self._done: bool = False
        self._emails: List[Email] = []
        self._actions_taken: List[Dict[str, Any]] = []
        self._action_log: List[Dict[str, Any]] = []
        self._cumulative_reward: float = 0.0

    # ── OpenEnv interface ────────────────────────────────────────────────────

    def reset(self, task_id: str = "task1") -> Observation:
        if task_id not in TASKS_EMAILS:
            raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(TASKS_EMAILS.keys())}")

        self._task_id = task_id
        self._step_count = 0
        self._done = False
        self._emails = list(TASKS_EMAILS[task_id])
        self._actions_taken = []
        self._action_log = []
        self._cumulative_reward = 0.0

        return self._make_observation(message=f"Task '{task_id}' started. Inbox loaded.")

    def step(self, action: Action) -> StepResult:
        if self._task_id is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            obs = self._make_observation(message="Episode already done.")
            return StepResult(observation=obs, reward=Reward(value=0.0), done=True)

        self._step_count += 1
        action_dict = action.model_dump()
        self._actions_taken.append(action_dict)

        reward, reward_msg = self._compute_step_reward(action)
        self._cumulative_reward += reward

        max_steps = TASK_META[self._task_id].max_steps
        if self._step_count >= max_steps:
            self._done = True

        log_entry = {**action_dict, "step": self._step_count, "step_reward": round(reward, 4)}
        self._action_log.append(log_entry)

        obs = self._make_observation(
            message=reward_msg,
            done=self._done,
        )
        return StepResult(
            observation=obs,
            reward=Reward(
                value=round(reward, 4),
                breakdown={"step_reward": round(reward, 4), "cumulative": round(self._cumulative_reward, 4)},
                message=reward_msg,
            ),
            done=self._done,
            info={
                "step": self._step_count,
                "max_steps": max_steps,
                "task_id": self._task_id,
                "actions_taken": len(self._actions_taken),
            },
        )

    def state(self) -> Dict[str, Any]:
        return {
            "task_id": self._task_id,
            "step": self._step_count,
            "done": self._done,
            "email_ids": [e.id for e in self._emails],
            "actions_taken": self._actions_taken,
            "cumulative_reward": round(self._cumulative_reward, 4),
        }

    def grade(self) -> Dict[str, Any]:
        """Run the task grader and return final score + breakdown."""
        if self._task_id is None:
            raise RuntimeError("No active episode — call reset() first.")

        grader = GRADERS[self._task_id]
        result = grader(self._actions_taken, self.state())
        return {
            "task_id": self._task_id,
            "final_score": result["score"],
            "breakdown": result.get("breakdown", {}),
            "message": result.get("message", ""),
            "total_steps": self._step_count,
        }

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _make_observation(self, message: str = "", done: bool = False) -> Observation:
        return Observation(
            task_id=self._task_id or "",
            step=self._step_count,
            emails=self._emails,
            inbox_size=len(self._emails),
            done=done or self._done,
            message=message,
            metadata={
                "max_steps": TASK_META[self._task_id].max_steps if self._task_id else 0,
                "actions_taken": len(self._actions_taken),
            },
        )

    def _compute_step_reward(self, action: Action) -> tuple[float, str]:
        """
        Intermediate step reward — provides signal before the episode ends.
        This rewards good incremental behaviour.
        """
        if self._task_id is None:
            return 0.0, "No task."

        ground_truth = TASKS_GROUND_TRUTH[self._task_id]
        atype = action.action_type
        eid = action.email_id

        # noop always gets a small penalty (agent should do something)
        if atype == "noop":
            return -0.02, "noop — no progress."

        if eid and eid not in {e.id for e in self._emails}:
            return -0.05, f"Unknown email_id '{eid}'."

        # Label reward
        if atype == "label" and eid:
            truth = ground_truth.get(eid)
            if isinstance(truth, dict):
                truth = truth.get("label")
            if truth is None:
                return 0.0, "Email not in ground truth."
            if action.label == truth:
                bonus = 0.05 if truth == "urgent" else 0.02
                return bonus, f"Correct label '{action.label}' for {eid}."
            else:
                return -0.02, f"Wrong label '{action.label}' (expected '{truth}') for {eid}."

        # Reply reward — check if reply is needed
        if atype == "reply" and eid:
            truth = ground_truth.get(eid)
            needs_reply = truth.get("needs_reply", False) if isinstance(truth, dict) else False
            reply_text = action.reply_text or ""
            if not needs_reply:
                return -0.03, f"Unnecessary reply to {eid}."
            if len(reply_text.strip()) < 20:
                return 0.0, "Reply too short — no reward."
            return 0.04, f"Reply sent to {eid}."

        # Route reward
        if atype == "route" and eid:
            truth = ground_truth.get(eid)
            if not isinstance(truth, dict):
                return -0.02, f"Email {eid} should not be routed."
            expected_action = truth.get("action")
            if expected_action != "route":
                return -0.02, f"Email {eid} should be '{expected_action}', not routed."
            expected_dept = (truth.get("route_to") or "").lower()
            actual_dept = (action.route_to or "").lower()
            if expected_dept and expected_dept in actual_dept:
                return 0.05, f"Correctly routed {eid} to {action.route_to}."
            return -0.01, f"Wrong department for {eid} (expected '{truth.get('route_to')}')."

        # Escalate reward
        if atype == "escalate" and eid:
            truth = ground_truth.get(eid)
            if isinstance(truth, dict) and truth.get("action") == "escalate":
                return 0.05, f"Correctly escalated {eid}."
            return -0.03, f"Unnecessary escalation of {eid}."

        # Archive reward
        if atype == "archive" and eid:
            truth = ground_truth.get(eid)
            if isinstance(truth, dict) and truth.get("action") == "archive":
                return 0.02, f"Correctly archived {eid}."
            return -0.01, f"Archiving {eid} may not be appropriate."

        return 0.0, "Action processed."

    @staticmethod
    def list_tasks() -> List[TaskInfo]:
        return list(TASK_META.values())
