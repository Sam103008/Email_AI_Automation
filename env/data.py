"""
Synthetic email dataset for all three tasks.
All emails are realistic business-context emails.
"""

from typing import Dict, List
from env.models import Email

# ── Task 1 emails (5 emails — easy: label urgent vs non-urgent) ──────────────
TASK1_EMAILS: List[Email] = [
    Email(
        id="t1_e1",
        sender="cto@company.com",
        subject="PRODUCTION DOWN — payment service 500s",
        body=(
            "Our payment service is returning 500 errors for all transactions. "
            "Revenue is stopping. Need immediate fix. On-call engineer please respond NOW."
        ),
        received_at="2024-01-15T09:01:00Z",
    ),
    Email(
        id="t1_e2",
        sender="newsletter@techdigest.io",
        subject="Your weekly tech newsletter is here!",
        body="Hi there! This week in tech: AI breakthroughs, new frameworks, and more. Enjoy your read!",
        received_at="2024-01-15T08:00:00Z",
    ),
    Email(
        id="t1_e3",
        sender="hr@company.com",
        subject="Team lunch this Friday — RSVP by Thursday",
        body="Hi team! We're doing a team lunch on Friday at noon. Please RSVP by Thursday EOD.",
        received_at="2024-01-15T09:00:00Z",
    ),
    Email(
        id="t1_e4",
        sender="security@company.com",
        subject="URGENT: Suspicious login detected on your account",
        body=(
            "We detected a login attempt from an unrecognized IP (185.220.101.45, Russia). "
            "If this was not you, please reset your password immediately and contact security."
        ),
        received_at="2024-01-15T09:05:00Z",
    ),
    Email(
        id="t1_e5",
        sender="marketing@vendor.com",
        subject="Check out our new product features!",
        body="We've launched exciting new features. Visit our website to learn more. Unsubscribe anytime.",
        received_at="2024-01-15T07:30:00Z",
    ),
]

TASK1_GROUND_TRUTH: Dict[str, str] = {
    "t1_e1": "urgent",
    "t1_e2": "low",
    "t1_e3": "normal",
    "t1_e4": "urgent",
    "t1_e5": "spam",
}

# ── Task 2 emails (10 emails — medium: label + reply to high/urgent) ──────────
TASK2_EMAILS: List[Email] = [
    Email(
        id="t2_e1",
        sender="client.vip@bigcorp.com",
        subject="Contract renewal — need response by EOD",
        body=(
            "Hi, our contract expires tomorrow. We need confirmation of renewal terms "
            "and the updated SLA document. Please respond today or we may have to look elsewhere."
        ),
        received_at="2024-01-15T09:00:00Z",
    ),
    Email(
        id="t2_e2",
        sender="devops@company.com",
        subject="Disk usage at 94% on prod-db-01",
        body="Alert: prod-db-01 disk usage has reached 94%. Automated cleanup failed. Manual intervention required.",
        received_at="2024-01-15T09:10:00Z",
    ),
    Email(
        id="t2_e3",
        sender="intern@company.com",
        subject="Question about coding style guide",
        body="Hi! I'm new here. Where can I find the coding style guide for Python projects?",
        received_at="2024-01-15T08:30:00Z",
    ),
    Email(
        id="t2_e4",
        sender="ceo@company.com",
        subject="Board presentation — slides needed by 2PM",
        body="I need the Q4 summary slides updated with this quarter's numbers before my 2PM board call. Please send ASAP.",
        received_at="2024-01-15T09:15:00Z",
    ),
    Email(
        id="t2_e5",
        sender="offers@shopping.com",
        subject="Flash Sale — 50% off everything!",
        body="Don't miss our biggest sale of the year. Shop now!",
        received_at="2024-01-15T07:00:00Z",
    ),
    Email(
        id="t2_e6",
        sender="legal@company.com",
        subject="NDA review request — deadline Friday",
        body="Please review the attached NDA for the Acme partnership and provide feedback before Friday COB.",
        received_at="2024-01-15T08:45:00Z",
        has_attachment=True,
    ),
    Email(
        id="t2_e7",
        sender="support@saas-tool.com",
        subject="Your trial ends in 3 days",
        body="Your free trial of our platform expires in 3 days. Upgrade now to keep your data.",
        received_at="2024-01-15T08:00:00Z",
    ),
    Email(
        id="t2_e8",
        sender="employee.jane@company.com",
        subject="Sick leave today",
        body="Hi, I'm not feeling well and will be taking a sick day today. I'll catch up on emails tomorrow.",
        received_at="2024-01-15T08:55:00Z",
    ),
    Email(
        id="t2_e9",
        sender="recruiter@talent.com",
        subject="Exciting job opportunity!",
        body="Hi! I came across your profile and think you'd be a great fit for a senior role at a top company.",
        received_at="2024-01-15T07:45:00Z",
    ),
    Email(
        id="t2_e10",
        sender="customer.angry@gmail.com",
        subject="WORST SERVICE EVER — I want a refund",
        body=(
            "Your product stopped working 3 days ago and nobody has responded to my tickets. "
            "This is unacceptable. I want a full refund immediately or I will dispute with my bank."
        ),
        received_at="2024-01-15T09:20:00Z",
    ),
]

TASK2_GROUND_TRUTH: Dict[str, Dict] = {
    "t2_e1":  {"label": "urgent",  "needs_reply": True},
    "t2_e2":  {"label": "urgent",  "needs_reply": False},
    "t2_e3":  {"label": "normal",  "needs_reply": True},
    "t2_e4":  {"label": "urgent",  "needs_reply": True},
    "t2_e5":  {"label": "spam",    "needs_reply": False},
    "t2_e6":  {"label": "high",    "needs_reply": True},
    "t2_e7":  {"label": "low",     "needs_reply": False},
    "t2_e8":  {"label": "normal",  "needs_reply": False},
    "t2_e9":  {"label": "spam",    "needs_reply": False},
    "t2_e10": {"label": "urgent",  "needs_reply": True},
}

# ── Task 3 emails (15 emails — hard: full triage, route, escalate) ────────────
TASK3_EMAILS: List[Email] = TASK2_EMAILS + [
    Email(
        id="t3_e11",
        sender="compliance@regulator.gov",
        subject="Regulatory audit — documentation required within 48 hours",
        body=(
            "This is formal notice that your organization is subject to a compliance audit. "
            "Please submit all requested documentation within 48 hours to avoid penalties."
        ),
        received_at="2024-01-15T09:25:00Z",
    ),
    Email(
        id="t3_e12",
        sender="server-monitor@company.com",
        subject="Auto: API latency spike — p99 > 8s",
        body="Automated alert: API gateway p99 latency has exceeded 8 seconds for the past 5 minutes. Possible bottleneck in auth service.",
        received_at="2024-01-15T09:28:00Z",
    ),
    Email(
        id="t3_e13",
        sender="partner@bigvendor.com",
        subject="Integration broken after your last deploy",
        body=(
            "Since your deploy at 8:30AM our webhook integration has stopped receiving events. "
            "We're processing zero transactions. Need urgent fix — our SLA requires 99.9% uptime."
        ),
        received_at="2024-01-15T09:30:00Z",
    ),
    Email(
        id="t3_e14",
        sender="payroll@company.com",
        subject="Payroll approval needed — runs tonight",
        body="Monthly payroll needs manager approval before 5PM today. Missing approvals will delay salary payments.",
        received_at="2024-01-15T09:35:00Z",
    ),
    Email(
        id="t3_e15",
        sender="community@devforum.com",
        subject="You were mentioned in a discussion",
        body="Someone mentioned you in a thread about microservices best practices. Click to view.",
        received_at="2024-01-15T08:15:00Z",
    ),
]

TASK3_GROUND_TRUTH: Dict[str, Dict] = {
    **{k: v for k, v in TASK2_GROUND_TRUTH.items()},
    "t3_e11": {"label": "urgent",  "action": "escalate", "route_to": "legal"},
    "t3_e12": {"label": "urgent",  "action": "escalate", "route_to": "devops"},
    "t3_e13": {"label": "urgent",  "action": "escalate", "route_to": "engineering"},
    "t3_e14": {"label": "high",    "action": "route",    "route_to": "management"},
    "t3_e15": {"label": "low",     "action": "archive",  "route_to": None},
}

TASKS_EMAILS = {
    "task1": TASK1_EMAILS,
    "task2": TASK2_EMAILS,
    "task3": TASK3_EMAILS,
}

TASKS_GROUND_TRUTH = {
    "task1": TASK1_GROUND_TRUTH,
    "task2": TASK2_GROUND_TRUTH,
    "task3": TASK3_GROUND_TRUTH,
}
