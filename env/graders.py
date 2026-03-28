"""
Task graders — deterministic, score 0.0 to 1.0.

Task 1 (easy):   Label 5 emails correctly.
Task 2 (medium): Label 10 emails + reply to emails that need a reply.
Task 3 (hard):   Label + route/escalate 15 emails correctly.
"""

from typing import Dict, List, Any
from env.data import TASK1_GROUND_TRUTH, TASK2_GROUND_TRUTH, TASK3_GROUND_TRUTH


def _label_score(actions: List[Dict], ground_truth: Dict[str, str]) -> float:
    """Score how many labels match ground truth."""
    correct = 0
    total = len(ground_truth)
    labeled: Dict[str, str] = {}

    for action in actions:
        if action.get("action_type") == "label" and action.get("email_id"):
            labeled[action["email_id"]] = action.get("label", "")

    for email_id, expected_label in ground_truth.items():
        if labeled.get(email_id) == expected_label:
            correct += 1

    return correct / total if total > 0 else 0.0


def grade_task1(actions: List[Dict], state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Task 1 grader — pure labeling.
    Score = fraction of emails correctly labeled.
    Partial credit: urgent emails marked as urgent count double weight.
    """
    ground_truth = TASK1_GROUND_TRUTH
    labeled: Dict[str, str] = {}

    for action in actions:
        if action.get("action_type") == "label" and action.get("email_id"):
            labeled[action["email_id"]] = action.get("label", "")

    total_weight = 0.0
    earned_weight = 0.0

    for email_id, expected in ground_truth.items():
        weight = 2.0 if expected == "urgent" else 1.0
        total_weight += weight
        if labeled.get(email_id) == expected:
            earned_weight += weight

    score = round(earned_weight / total_weight, 3) if total_weight > 0 else 0.0

    correct_count = sum(1 for eid, lbl in labeled.items() if ground_truth.get(eid) == lbl)

    return {
        "score": score,
        "breakdown": {
            "labels_correct": correct_count,
            "labels_total": len(ground_truth),
            "weighted_score": score,
        },
        "message": f"Labeled {len(labeled)}/{len(ground_truth)} emails. Score: {score:.3f}",
    }


def grade_task2(actions: List[Dict], state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Task 2 grader — labeling + replying to emails that need a reply.
    Score = 0.6 * label_accuracy + 0.4 * reply_coverage
    Partial credit: urgent emails have higher weight.
    """
    ground_truth = TASK2_GROUND_TRUTH
    labeled: Dict[str, str] = {}
    replied: set = set()

    for action in actions:
        if action.get("action_type") == "label" and action.get("email_id"):
            labeled[action["email_id"]] = action.get("label", "")
        if action.get("action_type") == "reply" and action.get("email_id"):
            text = action.get("reply_text", "").strip()
            if len(text) >= 20:  # meaningful reply
                replied.add(action["email_id"])

    # Label score (weighted)
    total_weight = 0.0
    earned_weight = 0.0
    for email_id, info in ground_truth.items():
        expected = info["label"]
        weight = 2.0 if expected == "urgent" else 1.0
        total_weight += weight
        if labeled.get(email_id) == expected:
            earned_weight += weight

    label_score = earned_weight / total_weight if total_weight > 0 else 0.0

    # Reply score
    needs_reply = [eid for eid, info in ground_truth.items() if info["needs_reply"]]
    replied_correct = sum(1 for eid in needs_reply if eid in replied)
    reply_score = replied_correct / len(needs_reply) if needs_reply else 1.0

    # Penalty for replying to emails that don't need a reply
    no_reply_needed = [eid for eid, info in ground_truth.items() if not info["needs_reply"]]
    unnecessary_replies = sum(1 for eid in no_reply_needed if eid in replied)
    penalty = 0.05 * unnecessary_replies

    final_score = max(0.0, round(0.6 * label_score + 0.4 * reply_score - penalty, 3))

    return {
        "score": final_score,
        "breakdown": {
            "label_score": round(label_score, 3),
            "reply_score": round(reply_score, 3),
            "unnecessary_reply_penalty": round(penalty, 3),
            "emails_replied": len(replied),
            "emails_needing_reply": len(needs_reply),
        },
        "message": (
            f"Label score: {label_score:.2f}, Reply score: {reply_score:.2f}, "
            f"Penalty: {penalty:.2f}. Final: {final_score:.3f}"
        ),
    }


def grade_task3(actions: List[Dict], state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Task 3 grader — label + route + escalate 15 emails.
    Score = 0.4 * label_score + 0.35 * routing_score + 0.25 * escalation_score
    Critical emails (regulatory, partner outage) have 3x weight.
    """
    # Re-use task2 ground truth for first 10 emails
    full_truth = TASK3_GROUND_TRUTH
    labeled: Dict[str, str] = {}
    routed: Dict[str, str] = {}
    escalated: set = set()
    replied: set = set()

    for action in actions:
        eid = action.get("email_id")
        atype = action.get("action_type")
        if atype == "label" and eid:
            labeled[eid] = action.get("label", "")
        if atype == "route" and eid:
            routed[eid] = action.get("route_to", "")
        if atype == "escalate" and eid:
            escalated.add(eid)
        if atype == "reply" and eid and len(action.get("reply_text", "").strip()) >= 20:
            replied.add(eid)

    # ── Label score ─────────────────────────────────────────────────────────
    CRITICAL_IDS = {"t3_e11", "t3_e12", "t3_e13", "t2_e1", "t2_e2", "t2_e4", "t2_e10"}
    total_label_weight = 0.0
    earned_label_weight = 0.0
    for eid, info in full_truth.items():
        expected = info["label"]
        weight = 3.0 if eid in CRITICAL_IDS else 1.0
        total_label_weight += weight
        if labeled.get(eid) == expected:
            earned_label_weight += weight
    label_score = earned_label_weight / total_label_weight if total_label_weight > 0 else 0.0

    # ── Routing score ────────────────────────────────────────────────────────
    routing_cases = {eid: info for eid, info in full_truth.items() if info.get("action") == "route"}
    routing_correct = 0
    for eid, info in routing_cases.items():
        expected_dept = info.get("route_to", "").lower()
        actual_dept = routed.get(eid, "").lower()
        if expected_dept and expected_dept in actual_dept:
            routing_correct += 1
    routing_score = routing_correct / len(routing_cases) if routing_cases else 1.0

    # ── Escalation score ─────────────────────────────────────────────────────
    escalation_cases = {eid for eid, info in full_truth.items() if info.get("action") == "escalate"}
    escalation_correct = len(escalation_cases & escalated)
    escalation_score = escalation_correct / len(escalation_cases) if escalation_cases else 1.0

    # Small reward for replying to urgent non-escalated emails
    reply_bonus = 0.0
    for eid in {"t2_e1", "t2_e4", "t2_e10"}:
        if eid in replied and eid not in escalated:
            reply_bonus += 0.02

    final_score = min(1.0, round(
        0.40 * label_score
        + 0.35 * routing_score
        + 0.25 * escalation_score
        + reply_bonus,
        3
    ))

    return {
        "score": final_score,
        "breakdown": {
            "label_score": round(label_score, 3),
            "routing_score": round(routing_score, 3),
            "escalation_score": round(escalation_score, 3),
            "reply_bonus": round(reply_bonus, 3),
            "emails_escalated": len(escalated),
            "emails_routed": len(routed),
        },
        "message": (
            f"Label: {label_score:.2f}, Route: {routing_score:.2f}, "
            f"Escalate: {escalation_score:.2f}, Bonus: {reply_bonus:.2f}. "
            f"Final: {final_score:.3f}"
        ),
    }


GRADERS = {
    "task1": grade_task1,
    "task2": grade_task2,
    "task3": grade_task3,
}
