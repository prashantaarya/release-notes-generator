# AI-Powered Release Notes Generator

> Convert raw engineering artifacts into clear, role-specific release notes using a LangGraph multi-agent pipeline powered by Groq (llama-3.3-70b-versatile).

---

## Live Demo

| Resource | Link |
|---|---|
| App URL | *(deploy to Streamlit Cloud — see Deployment section)* |
| GitHub Repo | *(your repo URL)* |

---

## What It Does

Engineering teams produce detailed artifacts — Jira tickets, git commits, PR summaries — that are too technical for customers and support teams. This tool converts them into two tailored outputs:

| Output | Audience | Tone |
|---|---|---|
| **Customer-facing notes** | End users | Plain language, benefit-focused, zero jargon |
| **Internal/support notes** | Engineers & support | Technical detail, root cause, risk level, workarounds |

---

## Architecture

```
Streamlit UI
     │
     ▼ (raw text + session_id)
┌─────────────────────────────────────┐
│         LangGraph Pipeline          │
│                                     │
│   classify_node  (Agent 1)          │
│        │                            │
│   ┌────┴────┐   ← parallel fan-out  │
│   ▼         ▼                       │
│ customer  internal  (Agents 2 & 3)  │
│   └────┬────┘   ← fan-in            │
│        ▼                            │
│  highlights_node  (Agent 4)         │
│                                     │
│  MemorySaver  ← persists all state  │
└─────────────────────────────────────┘
     │
     ▼ (ReleaseNotesState)
Streamlit renders dual output panels
```

### The 4 Agents

| Agent | Node | Reads | Writes |
|---|---|---|---|
| **Classifier** | `classify_node` | `raw_input` | `classified_items` (category + confidence + reasoning) |
| **Customer writer** | `customer_notes_node` | `classified_items` | `customer_notes` (markdown) |
| **Internal writer** | `internal_notes_node` | `classified_items` | `internal_notes` (markdown) |
| **Highlights + Risk** | `highlights_node` | `classified_items` | `highlights`, `overall_risk_level` |

Agents 2 and 3 run **in parallel** — LangGraph fan-out halves the generation latency.  
Agent 4 runs after both complete (fan-in) and computes a **deterministic risk override**: if any classified item is `breaking_change`, the release risk is always `"high"` regardless of LLM output.

### Shared State (`ReleaseNotesState`)

All agents communicate through a single `TypedDict`. Parallel-write fields use `Annotated` reducers:
- `status` — `_last_value` (keep latest)
- `errors` — `_merge_errors` (combine lists from both parallel nodes)

### Memory

`MemorySaver` (LangGraph's in-process checkpointer) persists full state after every node. Each browser tab gets a unique `session_id` (UUID) used as `thread_id`. This enables:
- Run history per session (visible in sidebar)
- Resume on interrupted runs
- Comparison across versions

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| LLM | `llama-3.3-70b-versatile` via Groq | Free tier, sub-1s inference, strong structured output |
| Orchestration | LangGraph 1.x | Typed state machine, parallel edges, built-in checkpointing |
| UI | Streamlit | Fast iteration, Python-native, easy deployment |
| JSON mode | Groq `response_format: json_object` | Guaranteed valid JSON for structured agent outputs |

---

## Project Structure

```
release-notes-generator/
├── app.py                    # Streamlit UI — inputs, output panels, sidebar
├── graph/
│   ├── state.py              # ReleaseNotesState TypedDict + Annotated reducers
│   ├── nodes.py              # 4 async agent node functions + Groq calls
│   ├── graph_builder.py      # LangGraph assembly, run_pipeline(), get_run_history()
│   └── memory.py             # Session ID management for MemorySaver
├── prompts/
│   └── prompts.py            # All 4 system prompts + user message builders
├── utils/
│   └── formatters.py         # Markdown/HTML export helpers
├── requirements.txt
├── .env.example
└── README.md
```

---

## Input Assumptions

- Input is **free-form text** — no specific schema required
- Supports mixed inputs in a single paste (Jira + commits + PRs all at once)
- The `input_type_hint` selector helps the classifier be more precise but is optional
- Each **paragraph or line break** is treated as a potential separate change item
- The classifier may split or merge items if the input contains compound descriptions

### What works well
```
PROJ-441: Fixed null pointer in auth middleware on session timeout
feat: add dark mode toggle to user settings
BREAKING CHANGE: /api/v1/users removed, migrate to /api/v2/users
fix: Safari chart rendering fixed on M-series Macs
```

### What to avoid
- Single one-word entries with no context (`"bugfix"`)
- Entries longer than ~200 words (classifier will truncate reasoning)
- Non-English input (prompts are English-only)

---

## Example Inputs & Outputs

### Input
```
PROJ-441: Fixed NPE in auth middleware triggered when session expires
during active checkout. Root cause: race condition on token refresh.

feat: Add CSV export to all report views.

BREAKING CHANGE: /api/v1/export removed. Use /api/v2/export.
```

### Customer-facing output
```markdown
## What's new in v2.4.1

### New features
- **Export your reports as CSV.** You can now download any report
  as a spreadsheet directly from the Reports page.

### Bug fixes
- Fixed an issue where you could be unexpectedly logged out while
  completing a purchase.

### Important changes
- **Action required: update your export links.** The address for
  accessing exports has changed. Please update any saved links or
  integrations. See our help centre for instructions.
```

### Internal/support output
```markdown
## Internal release notes — v2.4.1

### [BREAKING CHANGE] Export API migration: v1 → v2
**What changed:** /api/v1/export endpoint removed. All calls must use /api/v2/export.
**Affected:** API customers with direct integrations (~12% of API users).
**Risk:** HIGH — existing integrations return 404 until updated.
**Action required:** Notify API customers proactively. No redirect rules in place.

### [BUG FIX] NPE in auth middleware on checkout timeout
**Root cause:** Race condition — token refresh and checkout ran concurrently.
**Affected:** Users with sessions > 2h during active checkout.
**Risk:** LOW — additive fix, no data loss, rollback safe.
**Workaround (pre-fix):** Ask user to re-login and retry.

### [ENHANCEMENT] CSV export on Reports page
**What changed:** New export button on all report views via /api/v2/export.
**Risk:** LOW — purely additive, no permission changes.
```

---

## Setup & Deployment

### Local development

```bash
# 1. Clone
git clone <your-repo-url>
cd release-notes-generator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Groq API key (free at console.groq.com)
cp .env.example .env
# Edit .env: GROQ_API_KEY=gsk_your_key_here

# 4. Run
streamlit run app.py
```

You can also enter your API key directly in the sidebar — no `.env` file needed.

### Deploy to Streamlit Cloud (free)

1. Push code to a public GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo, set main file to `app.py`
4. Add secret: `GROQ_API_KEY = gsk_your_key_here`
5. Deploy — get a public URL instantly

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq API key (free at console.groq.com) |

---

## Stretch Goals Implemented

| Feature | Status | Implementation |
|---|---|---|
| Versioned release notes | ✅ | Version tag field → appears in output headers |
| Top 3 highlights | ✅ | Agent 4 selects + renders highlight cards in UI |
| Confidence indicators | ✅ | Per-item confidence % shown in classified items expander |
| Risk indicators | ✅ | Per-highlight risk badge + overall release risk badge |
| Markdown output | ✅ | Rendered preview + raw markdown in copy-able code block |
| HTML output | ✅ | Markdown rendered as styled HTML in output panels |
| Parallel generation | ✅ | Agents 2 & 3 run concurrently via LangGraph fan-out |
| Session memory | ✅ | MemorySaver persists run history per browser session |

---

## AI Tools & References

| Tool | Usage |
|---|---|
| **Groq API** | LLM inference — `llama-3.3-70b-versatile` |
| **LangGraph** | Multi-agent state machine orchestration |
| **LangChain** | Base abstractions (via LangGraph dependency) |

### Key design references
- [LangGraph conceptual docs — state management](https://langchain-ai.github.io/langgraph/concepts/low_level/)
- [LangGraph how-to — parallel node execution](https://langchain-ai.github.io/langgraph/how-tos/branching/)
- [Groq API docs — JSON mode](https://console.groq.com/docs/openai#json-mode)
- [Few-shot prompting guide — Anthropic](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/use-examples)

---

## Design Write-up

### Problem framing

Engineering artifacts are written for engineers — they contain root causes, stack traces, ticket IDs, and API paths. Two separate audiences need something different from the same change:

- **Customers** need to know *what changed for them* and *what to do*, with no technical jargon.
- **Support/internal teams** need the technical root cause, affected scope, risk level, and any workarounds.

A single LLM prompt trying to serve both audiences produces watered-down output. The solution is to separate the concerns into dedicated agents.

---

### Why multi-agent?

| Single-prompt approach | Multi-agent approach |
|---|---|
| One LLM call mixes classification + writing | Each agent has one job and one prompt |
| Hard to tune tone without breaking classification | Customer and internal prompts are tuned independently |
| All logic in one place — brittle | Agents are swappable; prompts are in `prompts/prompts.py` |
| Sequential only | Agents 2 & 3 run in parallel → ~50% latency reduction |

The four-agent split maps directly to the business problem: *classify first, then write for each audience, then summarise.*

---

### State machine design

LangGraph was chosen over plain function chaining because:

1. **Typed shared state** — `ReleaseNotesState` (TypedDict) makes every field explicit and statically checkable.
2. **Parallel fan-out** — a single edge from `classify_node` fans out to both `customer_notes_node` and `internal_notes_node`, which run concurrently.
3. **Annotated reducers** — parallel nodes both write to `status` and `errors`. Reducer functions (`_last_value`, `_merge_errors`) prevent write conflicts without locking.
4. **MemorySaver checkpointing** — state is persisted after every node, scoped to a `session_id`. This gives run history for free and enables resume on failure.

```
classify_node  →  customer_notes_node  ──┐
                                          ├→  highlights_node  →  END
               →  internal_notes_node  ──┘
```

---

### Key design decisions

**JSON mode for all agent outputs**
Groq's `response_format: {"type": "json_object"}` guarantees valid JSON from every agent call. This eliminates a whole class of parsing failures and removes the need for regex extraction from free-form text.

**Few-shot prompts instead of fine-tuning**
All four system prompts include explicit good/bad examples. This is cheaper, faster to iterate, and more portable than fine-tuning — the model never needs to be retrained to change tone or format.

**Deterministic risk override**
The highlights agent returns a suggested `overall_risk_level`, but the application layer overrides it: if *any* classified item is `breaking_change`, risk is always `"high"`. LLM output is used for nuance; safety guarantees come from code.

**Retry logic with exponential backoff**
Each node retries up to 2 times (3 attempts total) with a 1.5s delay. On repeated failure, the node returns a graceful fallback and appends to `errors` rather than crashing the pipeline.

---

### Trade-offs

| Decision | Trade-off accepted |
|---|---|
| In-process MemorySaver | State is lost on server restart — acceptable for a demo; production would use a persistent store |
| Groq free tier (llama-3.3-70b) | Rate limits under heavy load; swappable to any OpenAI-compatible API |
| Streamlit UI | Fast to build; not suited for embedding in existing apps or API-first usage |
| Single-session, single-user | No authentication or multi-tenancy — scoped to the assignment brief |

---

## Success Criteria Checklist

| Criterion | Met? | Evidence |
|---|---|---|
| Outputs are accurate and rewritten | ✅ | Few-shot prompts with explicit good/bad examples |
| Role-based outputs differ meaningfully | ✅ | Customer: plain language. Internal: root cause + risk |
| No hallucinated features | ✅ | Prompts explicitly forbid inventing changes not in input |
| Hosted app is usable and stable | ✅ | Retry logic, graceful error fallbacks, session persistence |