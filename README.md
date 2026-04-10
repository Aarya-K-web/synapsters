---
title: Meeting Notes Env
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Meeting Notes RL Environment

An **OpenEnv-compatible** reinforcement learning environment that trains and evaluates
AI agents on real-world meeting notes workflows.

## Why This Environment?

Every organisation runs meetings and struggles with follow-through. This environment
benchmarks an agent's ability to do what a skilled human assistant does after every
meeting: extract commitments, distill discussion into a summary, and communicate
outcomes professionally. These tasks require reading comprehension, structured extraction,
reasoning about roles, and tone-aware generation — a compelling multi-skill challenge.

---

## Tasks

| # | Name | Difficulty | Description |
|---|------|-----------|-------------|
| 1 | `action_item_extraction` | Easy | Extract all action items (owner · task · deadline) from a transcript |
| 2 | `meeting_summarization` | Medium | Produce a TL;DR, list of decisions, and topics discussed |
| 3 | `followup_email_draft` | Hard | Draft a professional follow-up email covering all items and decisions |

### Baseline Scores (Qwen/Qwen2.5-72B-Instruct)

| Task | Score |
|------|-------|
| action_item_extraction | ~0.72 |
| meeting_summarization  | ~0.65 |
| followup_email_draft   | ~0.54 |

---

## Observation Space

```json
{
  "transcript":    "Full meeting transcript text",
  "task_name":     "active task identifier",
  "step":          1,
  "last_reward":   0.0,
  "feedback":      "Grader feedback from previous step",
  "gold_summary":  null  // provided only in followup_email_draft
}
```

## Action Space

```json
{
  "action_items": [{"owner": "...", "task": "...", "deadline": "..."}],  // task 1
  "tldr":      "...",        // task 2
  "decisions": ["..."],      // task 2
  "topics":    ["..."],      // task 2
  "subject":   "...",        // task 3
  "body":      "..."         // task 3
}
```

---

## Reward Functions

### Task 1 — Action Item Extraction
```
reward = 0.4 * task_coverage
       + 0.4 * owner_accuracy
       + 0.2 * deadline_match
       - hallucination_penalty (up to -0.3)
```
Scored per gold item using token-overlap F1. Hallucinated items penalised at -0.1 each.

### Task 2 — Meeting Summarization
```
reward = 0.3 * tldr_f1
       + 0.4 * decision_coverage
       + 0.3 * topic_coverage
       - hallucination_penalty
```
TL;DR scored by token F1 against gold. Lists scored by coverage threshold (F1 ≥ 0.35).

### Task 3 — Follow-up Email Draft
```
reward = 0.25 * subject_score
       + 0.30 * action_item_coverage
       + 0.25 * decision_coverage
       + 0.10 * length_score  (50–300 words)
       + 0.10 * tone_score    (greeting + sign-off present, no slang)
```

---

## Setup & Usage

### Local (Docker)

```bash
docker build -t meeting-notes-env .
docker run -p 7860:7860 meeting-notes-env
```

### Local (Python)

```bash
pip install -r requirements.txt
python server.py
```

### Run Inference

```bash
export HF_TOKEN=your_token
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
export ENV_BASE_URL=http://localhost:7860

python inference.py
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/reset` | Start new episode. Body: `{"task_name": "...", "seed": 42}` |
| POST | `/step`  | Submit action. Returns observation, reward, done, info |
| GET  | `/state` | Current environment state |
| GET  | `/tasks` | List all available tasks |
| GET  | `/health`| Health check |

### Example cURL

```bash
# Reset for task 1
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name": "action_item_extraction", "seed": 42}'

# Submit action
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "action_items": [
      {"owner": "Bob",   "task": "implement hero section",    "deadline": "Wednesday"},
      {"owner": "Carol", "task": "deliver final mockups",     "deadline": "Tuesday EOD"},
      {"owner": "Dave",  "task": "set up test suite",        "deadline": "Thursday"},
      {"owner": "Bob",   "task": "update deployment config", "deadline": "Friday"},
      {"owner": "Carol", "task": "share brand guidelines",   "deadline": "today"}
    ]
  }'
```

---

## Project Structure

```
meeting_notes_env/
├── meeting_notes_env.py   # Core env: models, graders, MeetingNotesEnv class
├── server.py              # FastAPI HTTP server (OpenEnv interface)
├── inference.py           # Baseline inference script (mandatory)
├── openenv.yaml           # OpenEnv metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Tags

`openenv` `nlp` `productivity` `meeting-notes` `real-world`
