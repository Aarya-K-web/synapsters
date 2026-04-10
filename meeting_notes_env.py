"""
Meeting Notes RL Environment
=============================
Three tasks of increasing difficulty:
  Task 1 (easy):   action_item_extraction  — extract who/what/when from transcript
  Task 2 (medium): meeting_summarization   — produce TL;DR + decisions + topics
  Task 3 (hard):   followup_email_draft    — draft a professional follow-up email
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Pydantic models — Observation / Action / Reward
# ---------------------------------------------------------------------------

class ActionItem(BaseModel):
    owner: str
    task: str
    deadline: str

class MeetingNotesObservation(BaseModel):
    transcript: str
    task_name: str
    step: int
    last_reward: float = 0.0
    feedback: str = ""
    gold_summary: Optional[Dict[str, Any]] = None  # revealed after step 1 for task 3

class MeetingNotesAction(BaseModel):
    # Task 1: fill action_items
    action_items: Optional[List[ActionItem]] = None
    # Task 2: fill summary fields
    tldr: Optional[str] = None
    decisions: Optional[List[str]] = None
    topics: Optional[List[str]] = None
    # Task 3: fill email fields
    subject: Optional[str] = None
    body: Optional[str] = None

class MeetingNotesReward(BaseModel):
    value: float = Field(..., ge=0.0, le=1.0)
    breakdown: Dict[str, float] = {}
    feedback: str = ""


# ---------------------------------------------------------------------------
# Sample meeting transcripts + gold data
# ---------------------------------------------------------------------------

TRANSCRIPTS = [
    {
        "transcript": (
            "Attendees: Alice (PM), Bob (Eng), Carol (Design), Dave (QA)\n\n"
            "Alice: Let's kick off. We need to finalize the landing page by end of sprint.\n"
            "Bob: I'll implement the hero section. Should be done by Wednesday.\n"
            "Carol: I'll deliver the final mockups to Bob by Tuesday EOD.\n"
            "Alice: Great. Dave, can you set up the test suite for the landing page?\n"
            "Dave: Sure, I'll have that ready by Thursday.\n"
            "Alice: Also, Bob — please update the staging deployment config by Friday.\n"
            "Bob: Got it.\n"
            "Alice: One more — Carol, please share brand guidelines with the whole team today.\n"
            "Carol: Will do.\n"
            "Alice: Decisions: we're going with the blue colour scheme, and we'll use Vercel for deployment. "
            "Topics covered: sprint planning, design handoff, QA setup, deployment.\n"
        ),
        "gold_action_items": [
            {"owner": "Bob",   "task": "implement the hero section",          "deadline": "Wednesday"},
            {"owner": "Carol", "task": "deliver final mockups to Bob",        "deadline": "Tuesday EOD"},
            {"owner": "Dave",  "task": "set up the test suite for the landing page", "deadline": "Thursday"},
            {"owner": "Bob",   "task": "update the staging deployment config","deadline": "Friday"},
            {"owner": "Carol", "task": "share brand guidelines with the team","deadline": "today"},
        ],
        "gold_summary": {
            "tldr": "Sprint planning meeting to finalise the landing page, covering design handoff, QA setup, and deployment decisions.",
            "decisions": ["blue colour scheme", "Vercel for deployment"],
            "topics": ["sprint planning", "design handoff", "QA setup", "deployment"],
        },
        "attendees": ["Alice", "Bob", "Carol", "Dave"],
    },
    {
        "transcript": (
            "Attendees: Maya (CTO), Raj (Backend), Priya (Data), Sam (DevOps)\n\n"
            "Maya: We need to migrate the database to Postgres 15 before the next release.\n"
            "Raj: I'll write the migration scripts. I can have them ready by next Monday.\n"
            "Priya: I'll audit the existing data models and send a report by this Friday.\n"
            "Sam: I'll provision the new Postgres 15 instance on staging by Wednesday.\n"
            "Maya: Good. Sam, also update the CI/CD pipeline to support the new DB by next Thursday.\n"
            "Sam: Noted.\n"
            "Maya: Decisions: we will use connection pooling via PgBouncer, and all migrations "
            "must pass a rollback test before merging.\n"
            "Topics: database migration, data model audit, CI/CD update, staging provisioning.\n"
        ),
        "gold_action_items": [
            {"owner": "Raj",  "task": "write the migration scripts",                     "deadline": "next Monday"},
            {"owner": "Priya","task": "audit existing data models and send a report",    "deadline": "this Friday"},
            {"owner": "Sam",  "task": "provision the new Postgres 15 instance on staging","deadline": "Wednesday"},
            {"owner": "Sam",  "task": "update the CI/CD pipeline to support the new DB", "deadline": "next Thursday"},
        ],
        "gold_summary": {
            "tldr": "Planning meeting for the Postgres 15 database migration, covering scripts, data auditing, staging setup, and CI/CD changes.",
            "decisions": ["use PgBouncer for connection pooling", "all migrations must pass a rollback test"],
            "topics": ["database migration", "data model audit", "CI/CD update", "staging provisioning"],
        },
        "attendees": ["Maya", "Raj", "Priya", "Sam"],
    },
]


# ---------------------------------------------------------------------------
# Grader helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())

def _token_overlap_f1(pred: str, gold: str) -> float:
    pred_tokens = set(_normalise(pred).split())
    gold_tokens = set(_normalise(gold).split())
    if not gold_tokens:
        return 1.0
    if not pred_tokens:
        return 0.0
    common = pred_tokens & gold_tokens
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def _list_coverage(pred_list: List[str], gold_list: List[str], threshold: float = 0.35) -> float:
    if not gold_list:
        return 1.0
    matched = 0
    for gold_item in gold_list:
        best = max((_token_overlap_f1(p, gold_item) for p in pred_list), default=0.0)
        if best >= threshold:
            matched += 1
    return matched / len(gold_list)

def _hallucination_penalty(pred_list: List[str], gold_list: List[str], threshold: float = 0.35) -> float:
    if not pred_list:
        return 0.0
    hallucinated = 0
    for p in pred_list:
        best = max((_token_overlap_f1(p, g) for g in gold_list), default=0.0)
        if best < threshold:
            hallucinated += 1
    return min(hallucinated * 0.1, 0.3)


# ---------------------------------------------------------------------------
# Task graders
# ---------------------------------------------------------------------------

def grade_action_item_extraction(action: MeetingNotesAction, gold: dict) -> MeetingNotesReward:
    gold_items = gold["gold_action_items"]
    pred_items = action.action_items or []

    if not pred_items:
        return MeetingNotesReward(value=0.0, breakdown={}, feedback="No action items provided.")

    # Count score
    n_gold = len(gold_items)
    owner_score = 0.0
    task_score  = 0.0
    date_score  = 0.0

    for gi in gold_items:
        best_match = 0.0
        best_owner = 0.0
        best_task  = 0.0
        best_date  = 0.0
        for pi in pred_items:
            ts = _token_overlap_f1(pi.task, gi["task"])
            os_ = 1.0 if _normalise(pi.owner) == _normalise(gi["owner"]) else 0.0
            ds = _token_overlap_f1(pi.deadline, gi["deadline"])
            combined = (ts + os_ + ds) / 3
            if combined > best_match:
                best_match = combined
                best_owner = os_
                best_task  = ts
                best_date  = ds
        owner_score += best_owner
        task_score  += best_task
        date_score  += best_date

    owner_score /= n_gold
    task_score  /= n_gold
    date_score  /= n_gold

    # Hallucination penalty
    gold_tasks = [g["task"] for g in gold_items]
    pred_tasks = [p.task for p in pred_items]
    penalty = _hallucination_penalty(pred_tasks, gold_tasks)

    raw = 0.4 * task_score + 0.4 * owner_score + 0.2 * date_score - penalty
    value = round(max(0.0, min(1.0, raw)), 4)

    breakdown = {
        "task_coverage":  round(task_score,  3),
        "owner_accuracy": round(owner_score, 3),
        "deadline_match": round(date_score,  3),
        "hallucination_penalty": round(penalty, 3),
    }
    feedback = (
        f"Found {len(pred_items)} items vs {n_gold} gold. "
        f"Task coverage={task_score:.2f}, Owner={owner_score:.2f}, Deadline={date_score:.2f}, Penalty={penalty:.2f}"
    )
    return MeetingNotesReward(value=value, breakdown=breakdown, feedback=feedback)


def grade_meeting_summarization(action: MeetingNotesAction, gold: dict) -> MeetingNotesReward:
    gold_summary = gold["gold_summary"]

    tldr_score      = 0.0
    decision_score  = 0.0
    topic_score     = 0.0

    # TL;DR
    if action.tldr:
        tldr_score = _token_overlap_f1(action.tldr, gold_summary["tldr"])
    
    # Decisions
    pred_decisions = action.decisions or []
    gold_decisions = gold_summary["decisions"]
    decision_score = _list_coverage(pred_decisions, gold_decisions)
    dec_penalty    = _hallucination_penalty(pred_decisions, gold_decisions)

    # Topics
    pred_topics = action.topics or []
    gold_topics = gold_summary["topics"]
    topic_score = _list_coverage(pred_topics, gold_topics)
    top_penalty = _hallucination_penalty(pred_topics, gold_topics)

    raw = (0.3 * tldr_score
           + 0.4 * decision_score - dec_penalty * 0.4
           + 0.3 * topic_score    - top_penalty * 0.3)
    value = round(max(0.0, min(1.0, raw)), 4)

    breakdown = {
        "tldr_f1":        round(tldr_score,     3),
        "decision_cover": round(decision_score, 3),
        "topic_cover":    round(topic_score,    3),
    }
    feedback = (
        f"TL;DR F1={tldr_score:.2f}, Decision coverage={decision_score:.2f}, "
        f"Topic coverage={topic_score:.2f}"
    )
    return MeetingNotesReward(value=value, breakdown=breakdown, feedback=feedback)


def grade_followup_email(action: MeetingNotesAction, gold: dict) -> MeetingNotesReward:
    gold_items   = gold["gold_action_items"]
    gold_summary = gold["gold_summary"]
    subject = action.subject or ""
    body    = action.body    or ""
    full_text = (subject + " " + body).lower()

    # Subject quality (no generic "meeting notes" only)
    generic_subjects = {"meeting notes", "follow up", "follow-up", "meeting summary"}
    subj_score = 0.0
    if subject:
        normalised_subj = _normalise(subject)
        if normalised_subj not in generic_subjects and len(subject) > 5:
            subj_score = min(1.0, _token_overlap_f1(subject, gold_summary["tldr"]) * 2)
            subj_score = max(subj_score, 0.4)  # credit for any non-generic subject

    # Action item coverage
    ai_scores = []
    for gi in gold_items:
        owner_present    = gi["owner"].lower() in full_text
        task_present     = _token_overlap_f1(body, gi["task"]) > 0.25
        deadline_present = any(w in full_text for w in _normalise(gi["deadline"]).split())
        ai_scores.append((owner_present + task_present + deadline_present) / 3)
    ai_coverage = sum(ai_scores) / len(ai_scores) if ai_scores else 0.0

    # Decision coverage
    dec_coverage = _list_coverage([body], gold_summary["decisions"], threshold=0.3)

    # Length compliance (50–300 words)
    word_count = len(body.split())
    if 50 <= word_count <= 300:
        length_score = 1.0
    elif word_count < 50:
        length_score = max(0.0, word_count / 50)
    else:
        length_score = max(0.0, 1.0 - (word_count - 300) / 300)

    # Professional tone heuristics
    tone_score = 0.0
    greetings  = ["hi ", "hello ", "dear ", "good morning", "good afternoon"]
    signoffs   = ["regards", "best", "sincerely", "thanks", "thank you", "cheers"]
    has_greet  = any(g in body.lower() for g in greetings)
    has_sign   = any(s in body.lower() for s in signoffs)
    slang      = ["gonna", "wanna", "lol", "btw", "omg", "tbh"]
    has_slang  = any(s in body.lower() for s in slang)
    tone_score = (0.5 * has_greet + 0.5 * has_sign) * (0.5 if has_slang else 1.0)

    raw = (0.25 * subj_score
           + 0.30 * ai_coverage
           + 0.25 * dec_coverage
           + 0.10 * length_score
           + 0.10 * tone_score)
    value = round(max(0.0, min(1.0, raw)), 4)

    breakdown = {
        "subject_score":    round(subj_score,   3),
        "action_item_coverage": round(ai_coverage, 3),
        "decision_coverage":round(dec_coverage, 3),
        "length_score":     round(length_score, 3),
        "tone_score":       round(tone_score,   3),
    }
    feedback = (
        f"Subject={subj_score:.2f}, AI coverage={ai_coverage:.2f}, "
        f"Decisions={dec_coverage:.2f}, Length={length_score:.2f} ({word_count}w), Tone={tone_score:.2f}"
    )
    return MeetingNotesReward(value=value, breakdown=breakdown, feedback=feedback)


# ---------------------------------------------------------------------------
# Environment class
# ---------------------------------------------------------------------------

TASK_NAMES = ["action_item_extraction", "meeting_summarization", "followup_email_draft"]

class MeetingNotesEnv:
    """
    OpenEnv-compatible meeting notes environment.

    step(action)  -> (observation, reward, done, info)
    reset()       -> observation
    state()       -> dict with current env state
    """

    def __init__(self, task_name: str = "action_item_extraction", seed: Optional[int] = None):
        assert task_name in TASK_NAMES, f"Unknown task: {task_name}. Choose from {TASK_NAMES}"
        self.task_name = task_name
        self._rng = random.Random(seed)
        self._transcript_data: dict = {}
        self._step_count: int = 0
        self._done: bool = False
        self._rewards: List[float] = []
        self._max_steps: int = 3  # single-turn tasks; allow up to 3 attempts for partial credit

    def reset(self) -> MeetingNotesObservation:
        self._transcript_data = self._rng.choice(TRANSCRIPTS)
        self._step_count = 0
        self._done = False
        self._rewards = []
        return self._make_obs(feedback="", last_reward=0.0)

    def step(self, action: MeetingNotesAction) -> tuple[MeetingNotesObservation, float, bool, dict]:
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")

        self._step_count += 1

        # Grade
        reward_obj = self._grade(action)
        reward = reward_obj.value
        self._rewards.append(reward)

        # Episode ends when agent achieves >= 0.9 OR exhausts max steps
        done = (reward >= 0.9) or (self._step_count >= self._max_steps)
        self._done = done

        obs = self._make_obs(feedback=reward_obj.feedback, last_reward=reward)
        info = {
            "breakdown": reward_obj.breakdown,
            "step": self._step_count,
            "rewards_so_far": list(self._rewards),
        }
        return obs, reward, done, info

    def state(self) -> dict:
        return {
            "task_name":    self.task_name,
            "step":         self._step_count,
            "done":         self._done,
            "rewards":      list(self._rewards),
            "transcript":   self._transcript_data.get("transcript", ""),
        }

    # ------------------------------------------------------------------
    def _make_obs(self, feedback: str, last_reward: float) -> MeetingNotesObservation:
        # For task 3, reveal gold summary so the agent can reference it
        gold_summary = None
        if self.task_name == "followup_email_draft":
            gold_summary = self._transcript_data.get("gold_summary")
        return MeetingNotesObservation(
            transcript=self._transcript_data.get("transcript", ""),
            task_name=self.task_name,
            step=self._step_count,
            last_reward=last_reward,
            feedback=feedback,
            gold_summary=gold_summary,
        )

    def _grade(self, action: MeetingNotesAction) -> MeetingNotesReward:
        if self.task_name == "action_item_extraction":
            return grade_action_item_extraction(action, self._transcript_data)
        elif self.task_name == "meeting_summarization":
            return grade_meeting_summarization(action, self._transcript_data)
        elif self.task_name == "followup_email_draft":
            return grade_followup_email(action, self._transcript_data)
        else:
            raise ValueError(f"Unknown task: {self.task_name}")
