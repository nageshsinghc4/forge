# Forge — Multi Agent AI Learning System

An AI-powered personalised learning system orchestrated by eight specialised agents, with SM-2 spaced repetition driving long-term knowledge retention.

Blog link: [Intelligent Machines](https://github.com/nageshsinghc4/forge)

Demo: [Youtube](https://youtu.be/2UI-B16Ds1c)

**Stack:** Python 3.13 · LangGraph · LangChain · Azure OpenAI · Panel · SQLite · Tavily MCP · SM-2

---

## Table of Contents

1. [Overview](#overview)
2. [Multi-Agent Architecture](#multi-agent-architecture)
3. [Coach Agent & LangGraph Orchestration](#coach-agent--langgraph-orchestration)
4. [Specialised Agents](#specialised-agents)
5. [SM-2 Spaced Repetition Algorithm](#sm-2-spaced-repetition-algorithm)
6. [Session Data Flow](#session-data-flow)
7. [Setup & Configuration](#setup--configuration)
8. [Project Structure](#project-structure)
9. [Tech Stack](#tech-stack)

---

## Overview

Forge decomposes the entire learning lifecycle into discrete agent responsibilities. Rather than a monolithic tutor, it coordinates a **curriculum planner**, an **adaptive quiz engine**, a **resource discovery service**, a **scenario generator**, a **flashcard engine**, a **revision scheduler**, and a **performance analyst** — all orchestrated by a central **Coach Agent** backed by a LangGraph state machine.

Every quiz result feeds the SM-2 algorithm, which schedules each topic's next review date based on the learner's demonstrated recall quality. Topics a learner finds easy are pushed further into the future; weak topics stay on short cycles.

| Metric | Value |
|--------|-------|
| Specialised AI agents | 8 |
| Learning modes | 4 (Session, Chat, Socratic, Scenario) |
| Topics per curriculum | 15 – 25 |
| Spaced repetition | SM-2 algorithm |
| Persistence | SQLite (local, zero-config) |

---

## Multi-Agent Architecture

### Design principle

Every agent owns a single domain. Agents communicate exclusively through typed return values and the shared `LearnerProfile` data model — there are **no point-to-point calls between specialised agents**. All coordination flows through the Coach Agent.

```
                        ┌─────────────────────┐
                        │                     │
          ┌─────────────│    Coach Agent      │─────────────┐
          │             │  (coach_agent.py)   │             │
          │             │                     │             │
          │             └──────────┬──────────┘             │
          │                        │                        │
          │          ┌─────────────┼─────────────┐          │
          │          │             │             │          │
          ▼          ▼             ▼             ▼          ▼
   ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
   │    Plan    │ │    Quiz    │ │  Resource  │ │  Revision  │
   │   Agent   │ │   Agent   │ │   Agent   │ │   Agent   │
   └────────────┘ └────────────┘ └────────────┘ └────────────┘

          ┌─────────────┬─────────────┬─────────────┐
          │             │             │             │
          ▼             ▼             ▼             ▼
   ┌────────────┐ ┌────────────┐ ┌────────────┐
   │ Flashcard  │ │  Scenario  │ │Performance │
   │   Agent   │ │   Agent   │ │   Agent   │
   └────────────┘ └────────────┘ └────────────┘
```

### Shared data contracts

All agents read from and write to these Pydantic models:

| Model | Purpose |
|-------|---------|
| `LearnerProfile` | Central state: curriculum, quiz history, SM-2 queue, strengths, streaks |
| `QuizQuestion` | Question text, options, correct answer, difficulty, subtopic |
| `QuizResult` | Score, correct count, weak/strong subtopics, timestamp |
| `RevisionItem` | Topic, ease factor, interval, repetitions, next review date |
| `Resource` | Title, URL, type, estimated time, style tags |
| `Topic` | Name, module, dependencies, priority, estimated hours |

---

## Coach Agent & LangGraph Orchestration

The Coach Agent compiles **two separate LangGraph state graphs**. Each is a deterministic sequence of nodes that handles state threading and error propagation automatically.

### Graph 1 — Session Preparation

```
START → assess → resources → quiz → END
```

| Node | Responsibility |
|------|---------------|
| `assess` | Checks SM-2 overdue revisions first; falls back to next unblocked topic from the curriculum dependency graph |
| `resources` | Calls Resource Agent to fetch and rank learning material via Tavily MCP |
| `quiz` | Calls Quiz Agent to generate 10 adaptive questions for the selected topic |

### Graph 2 — Session Analysis (post-quiz)

```
START → analyze → END
```

| Node | Responsibility |
|------|---------------|
| `analyze` | Updates SM-2 queue, updates strengths/weak spots, increments streak, marks topic complete if score ≥ 0.70, calls Performance Agent, emits LLM-generated coach message, persists profile |

### Conversational modes

Beyond structured sessions, the Coach Agent exposes two conversational APIs:

**`chat_with_coach(profile, message, history)`**
Full learner context is injected into the system prompt — progress %, strengths, weak spots, streak, overdue revisions. The LLM acts as an informed coach aware of the learner's complete history. `temperature=0.7`

**`socratic_chat(profile, topic, history)`**
Strict Socratic method enforcement. The LLM never gives direct answers — it asks exactly one probing question per turn, escalating from recall → application → synthesis. After 7+ turns it offers a summary then asks whether to continue. `temperature=0.7`

---

## Specialised Agents

### Plan Agent — `agents/plan_agent.py`

**Role:** Curriculum architecture  
**Triggered:** Once at onboarding, or when the learner updates their goal

Generates a 15–25 topic curriculum from the learner's goal, deadline, daily time budget, learning style, and prior knowledge. Topics carry **dependency edges** — the next-topic resolver respects prerequisites before priority.

```python
build_curriculum(profile: LearnerProfile) -> List[Topic]
get_next_topic(profile: LearnerProfile) -> str
```

- Output: JSON array of topics with `name`, `module`, `dependencies`, `priority`, `estimated_hours`
- `temperature=0.3` — low randomness for deterministic planning

---

### Quiz Agent — `agents/quiz_agent.py`

**Role:** Adaptive assessment  
**Triggered:** At the start of every learning session

Generates exactly 10 questions per session in a deliberate mix:
- 7 multiple-choice
- 2 scenario-based
- 1 conceptual

**Adaptive difficulty logic:**
```python
def infer_difficulty(profile, topic):
    past_scores = [r.score for r in profile.quiz_history if r.topic == topic]
    avg = sum(past_scores) / len(past_scores)
    if avg > 0.85: return 4   # push harder
    if avg < 0.60: return 2   # ease back
    return 3                  # intermediate
```

- `temperature=0.5` — balanced randomness for question variety

---

### Resource Agent — `agents/resource_agent.py`

**Role:** Learning material discovery  
**Triggered:** At the start of every session, after topic selection

Pipeline:
1. **Tavily Search** via MCP (async-compatible)
2. **YouTube Search** (`site:youtube.com` queries)
3. **LLM ranking** — re-ranks by learner style and goal
4. **Filtering** — excludes already-used resource URLs
5. Returns top 6 resources

Learning style hints injected into search:

| Style | Search modifier |
|-------|----------------|
| Visual | `tutorial video diagram infographic` |
| Auditory | `podcast lecture audio explanation` |
| Reading | `article guide documentation deep-dive` |
| Kinesthetic | `hands-on project exercise practice lab` |

Graceful fallback: if MCP fails, generates 6 well-known resource suggestions using platform heuristics. `temperature=0.3`

---

### Flashcard Agent — `agents/flashcard_agent.py`

**Role:** Spaced repetition support  
**Triggered:** On-demand from dashboard

Produces Anki-style flashcards in a deliberate composition per topic:

| Count | Type | Example front |
|-------|------|--------------|
| 3 | Definition | "What is X?" |
| 2 | Comparison | "X vs Y — key differences?" |
| 2 | Application | "When would you use X?" |
| 1 | Real-world | "Give an example of X in production" |

Output: `{"front": "...", "back": "...", "subtopic": "...", "type": "..."}` · `temperature=0.5`

---

### Scenario Agent — `agents/scenario_agent.py`

**Role:** Applied, case-based learning  
**Triggered:** On-demand; can follow any session

Generates corporate crisis case studies structured as:

```json
{
  "title": "compelling case title",
  "company": "name + industry",
  "crisis": "detailed situation with numbers (3-4 sentences)",
  "challenge": "exact decision required (1-2 sentences)",
  "hints": ["concept 1", "concept 2", "common mistake"],
  "ideal_approach": "expert outline (2-3 sentences)"
}
```

Evaluates open-ended learner responses on a 0–1 rubric:

| Score | Verdict | Meaning |
|-------|---------|---------|
| 0.90 – 1.00 | Excellent | All aspects covered, correct frameworks, nuanced |
| 0.70 – 0.89 | Good | Main points covered, minor gaps |
| 0.50 – 0.69 | Partial | Partial identification, incomplete |
| 0.00 – 0.49 | Needs Work | Missing core concepts |

Generation: `temperature=0.65` · Evaluation: `temperature=0.4`

---

### Revision Agent — `agents/revision_agent.py`

**Role:** SM-2 queue management  
**Triggered:** After every quiz, via `end_session()`

Maintains the `revision_queue` on the learner profile. After each quiz it inserts new topics or updates existing entries via `sm2.update_revision_item()`. The Coach Agent's `assess` node checks this queue at the start of every session to prioritise overdue items.

```python
update_revision_queue(profile, quiz_result) -> LearnerProfile
get_today_revisions(profile) -> List[RevisionItem]  # next_review <= today
get_revision_schedule(profile) -> List[dict]         # full schedule, sorted
```

---

### Performance Agent — `agents/performance_agent.py`

**Role:** Analytics and pattern detection  
**Triggered:** After every session, via the `analyze` node

Computes local statistics without any LLM call:
- `topic_averages` — average score per topic across all attempts
- `weak_spots` — topics with average < 60%
- `plateaus` — topics with low score variance across the last 3 attempts
- `strong_topics` — topics with average ≥ 85%
- `velocity` — sessions required to reach mastery per topic

Then calls the LLM once to generate a 2-sentence narrative:

```json
{
  "analysis": "pattern observed across last 10 sessions",
  "recommendation": "one actionable next step"
}
```

Also detects **knowledge decay**: topics in `strengths` not reviewed in 14+ days. `temperature=0.4`

---

## SM-2 Spaced Repetition Algorithm

### How it works

The SM-2 algorithm (SuperMemo 2) computes the optimal number of days before each topic needs review. After each quiz the system updates an **ease factor** (how easy this topic is for the learner) and an **interval** (days until next review) for that topic.

### Three-phase learning

```
Phase 1 — Initial:       interval 0 → 1 day      (first study)
Phase 2 — Consolidation: interval 1 → 6 days     (first recall)
Phase 3 — Retention:     interval 6 → 6×EF → …  (exponential growth)
```

### Core functions (`sm2.py`)

```python
def next_review_interval(ease_factor, interval, quality) -> int:
    if quality < 3:
        return 1                              # failed recall → reset
    if interval == 0:
        return 1                              # first learning
    if interval == 1:
        return 6                              # second learning
    return round(interval * ease_factor)      # exponential growth

def update_ease_factor(ef, quality) -> float:
    new_ef = ef + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
    return max(1.3, new_ef)                   # floor prevents runaway gaps

def score_to_quality(score: float) -> int:
    # Bridges quiz evaluation → SM-2 scheduling
    if score >= 0.95: return 5
    if score >= 0.85: return 4
    if score >= 0.70: return 3
    if score >= 0.50: return 2
    if score >= 0.30: return 1
    return 0
```

### Score → Quality → Schedule

| Quality | Quiz score | Ease factor effect | Interval direction |
|---------|-----------|--------------------|--------------------|
| 5 | ≥ 95% | Increases (+0.1) | Long gap |
| 4 | 85 – 94% | Slight increase | Longer gap |
| 3 | 70 – 84% | Stable | Moderate gap |
| 2 | 50 – 69% | Decreases | Short gap |
| 1 | 30 – 49% | Decreases (reset) | 1 day |
| 0 | < 30% | Significant decrease | 1 day |

### Interval growth example

Starting ease factor = 2.5. After each successful review (quality 5):

```
Review 1 → interval: 1 day
Review 2 → interval: 6 days
Review 3 → interval: 15 days   (6 × 2.5)
Review 4 → interval: 39 days   (15 × 2.6)
Review 5 → interval: 103 days  (39 × 2.65)
```

A learner who struggles (quality 2) stays at 1–6 day intervals. A learner who aces reviews (quality 5) spends progressively less time revisiting mastered material.

> **Key property:** Topics are marked **complete** when quiz score ≥ 0.70, but the revision queue continues to schedule them to prevent knowledge decay over time.

---

## Session Data Flow

### Onboarding

```
User fills form
    │  name, goal, deadline, daily_time_budget, style, pace, prior_knowledge
    ▼
Create LearnerProfile (minimal)
    ▼
Plan Agent  ──async in background──▶  15-25 topics with dependency graph
    ▼
SQLite save
    ▼
Dashboard
```

### Learning session

```
User clicks "Start Session"
    ▼
coach.start_session(profile)    ← Graph 1
    ├── assess: SM-2 overdue? → revision topic
    │          else           → next curriculum topic
    ├── resources: Tavily MCP + YouTube + LLM rank → top 6
    └── quiz: 10 adaptive questions
    ▼
User answers 10 questions
    ▼
quiz_agent.evaluate_quiz()      ← local scoring (no LLM)
    ▼
coach.end_session(profile, quiz_result)   ← Graph 2
    ├── revision_agent.update_revision_queue()   → SM-2 update
    ├── update strengths / weak_spots
    ├── mark topic complete if score ≥ 0.70
    ├── increment streak counter
    ├── performance_agent.analyze_performance()
    └── LLM generates coach message
    ▼
SQLite save → results displayed
```

---

## Setup & Configuration

### Prerequisites

- Python 3.13+
- Azure OpenAI resource with a deployed model
- Tavily API key (for resource discovery)

### Installation

```bash
git clone <repo-url>
cd forge
pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root:

```bash
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-api-key>
OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_DEPLOYMENT=<deployment-name>
TAVILY_API_KEY=<tavily-search-key>
```

### Run

```bash
panel serve app.py --autoreload
```

Open `http://localhost:5006`. The SQLite database (`learning_agent.db`) is created automatically on first run.

---

## Project Structure

```
forge/
├── app.py                  # Panel web UI, view routing, reactive state (~3500 lines)
├── models.py               # Pydantic models: LearnerProfile, QuizQuestion, RevisionItem, …
├── database.py             # SQLite persistence (save / load / list / delete)
├── sm2.py                  # SM-2 algorithm: interval, ease factor, quality mapping
├── requirements.txt
├── .env                    # Azure OpenAI + Tavily credentials (not committed)
│
└── agents/
    ├── __init__.py
    ├── llm_client.py       # Singleton AzureChatOpenAI client
    ├── coach_agent.py      # LangGraph orchestrator + conversational & Socratic modes
    ├── plan_agent.py       # Curriculum planner (15-25 topics, dependency graph)
    ├── quiz_agent.py       # Adaptive question generation & evaluation
    ├── flashcard_agent.py  # Anki-style flashcard generation
    ├── scenario_agent.py   # Corporate case studies + rubric scoring
    ├── resource_agent.py   # Tavily MCP search + style-aware ranking
    ├── revision_agent.py   # SM-2 queue management
    └── performance_agent.py # Analytics: plateaus, decay, velocity
```

---

## Tech Stack

| Library | Role |
|---------|------|
| **LangGraph** | State machine orchestration for multi-step agent flows |
| **LangChain** | LLM abstractions, message types (`SystemMessage`, `HumanMessage`), prompt chaining |
| **Azure OpenAI** | LLM backend via `AzureChatOpenAI` for all agents |
| **Panel** | Reactive web UI with `param`-based state management |
| **Pydantic** | Data models, validation, JSON serialisation |
| **Tavily MCP** | Web search for resource discovery via Model Context Protocol |
| **SQLite** | Local learner profile persistence — no server required |
| **HvPlot / Bokeh** | Interactive progress charts in the dashboard |
| **Rich** | Terminal output formatting |

### Temperature strategy

Agents use deliberate temperature settings tuned to their task:

| Temperature | Task type | Agents |
|-------------|-----------|--------|
| 0.3 – 0.4 | Deterministic — evaluation, ranking, analytics | Plan, Resource, Scenario (eval), Performance |
| 0.5 – 0.65 | Generative — questions, flashcards, case studies | Quiz, Flashcard, Scenario (gen) |
| 0.7 | Conversational — coaching, Socratic dialogue | Coach (chat & Socratic) |
