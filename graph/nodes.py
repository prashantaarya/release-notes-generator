# Node definitions for the graph
"""
graph/nodes.py
--------------
The 4 LangGraph agent node functions.

Each node:
  1. Reads what it needs from ReleaseNotesState
  2. Builds a prompt using helpers from prompts.py
  3. Calls Groq (llama-3.3-70b-versatile) via the Groq SDK
  4. Parses the response
  5. Returns a PARTIAL state dict — LangGraph merges it into full state

Key design decisions:
  - Nodes are plain async functions — easy to test in isolation
  - JSON parsing has a safe fallback so one bad LLM response never
    crashes the whole pipeline
  - Retry logic (up to 2 retries) handles transient Groq API errors
  - Status field is updated at each node so Streamlit can show progress
"""

import os
import json
import uuid
import time
import asyncio
import logging
from datetime import date
from typing import Any

from groq import AsyncGroq
from graph.state import ReleaseNotesState, ClassifiedItem, HighlightItem
from prompts.prompts import (
    CLASSIFIER_SYSTEM_PROMPT,
    CUSTOMER_NOTES_SYSTEM_PROMPT,
    INTERNAL_NOTES_SYSTEM_PROMPT,
    HIGHLIGHTS_SYSTEM_PROMPT,
    build_classifier_prompt,
    build_customer_notes_prompt,
    build_internal_notes_prompt,
    build_highlights_prompt,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------

MODEL         = "openai/gpt-oss-120b"
MAX_TOKENS    = 2048
TEMPERATURE   = 0.2
MAX_RETRIES   = 2
RETRY_DELAY   = 1.5


# -----------------------------------------------------------------
# Shared Groq client helper
# -----------------------------------------------------------------

def _get_client() -> AsyncGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or export it in your shell."
        )
    return AsyncGroq(api_key=api_key)


async def _call_groq(
    system_prompt: str,
    user_prompt: str,
    expect_json: bool = True,
    caller: str = "unknown",
) -> str:
    """
    Call the Groq API with retry logic.
    expect_json=True activates Groq JSON mode (guaranteed valid JSON).
    """
    client = _get_client()
    last_error: Exception | None = None
    total_attempts = MAX_RETRIES + 1

    for attempt in range(total_attempts):
        logger.debug(
            "[%s] 🤖 Groq call  attempt=%d/%d  model=%s  json_mode=%s  prompt_chars=%d",
            caller, attempt + 1, total_attempts, MODEL, expect_json, len(user_prompt),
        )
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
            }
            if expect_json:
                kwargs["response_format"] = {"type": "json_object"}

            response = await client.chat.completions.create(**kwargs)
            content  = response.choices[0].message.content.strip()
            elapsed  = time.perf_counter() - t0
            logger.debug(
                "[%s] ✅ Groq OK  elapsed=%.2fs  response_chars=%d  preview=%.80r",
                caller, elapsed, len(content), content,
            )
            return content

        except Exception as exc:
            elapsed    = time.perf_counter() - t0
            last_error = exc
            logger.warning(
                "[%s] ⚠️  Groq attempt %d/%d FAILED after %.2fs: %s",
                caller, attempt + 1, total_attempts, elapsed, exc,
            )
            if attempt < MAX_RETRIES:
                logger.debug("[%s] ↻  retrying in %.1fs...", caller, RETRY_DELAY)
                await asyncio.sleep(RETRY_DELAY)

    raise RuntimeError(f"Groq API failed after {total_attempts} attempts. Last: {last_error}")


def _safe_parse_json(raw: str, fallback: Any) -> Any:
    """
    Parse JSON safely. Unwraps single-key wrapper objects that
    Groq JSON mode sometimes produces: {"items": [...]} -> [...]
    """
    try:
        parsed = json.loads(raw)
        # Unwrap single-key objects
        if isinstance(parsed, dict) and len(parsed) == 1:
            inner = next(iter(parsed.values()))
            if isinstance(inner, (list, dict)):
                return inner
        return parsed
    except json.JSONDecodeError as exc:
        logger.error("JSON parse failed: %s | raw: %.200s", exc, raw)
        return fallback


# -----------------------------------------------------------------
# NODE 1 — classify_node
# -----------------------------------------------------------------

async def classify_node(state: ReleaseNotesState) -> dict:
    """
    Agent 1 — Classifier
    Reads : raw_input, input_type_hint
    Writes: classified_items, run_id, status
    Splits the raw input into individual changes and labels each one
    as bug_fix, enhancement, or breaking_change.
    """
    NODE = "classify_node"
    t_start = time.perf_counter()
    logger.info("[%s] ▶ START  input_type=%s  input_chars=%d",
                NODE, state.get("input_type_hint", "mixed"), len(state.get("raw_input", "")))
    logger.debug("[%s] raw_input preview: %.120r", NODE, state.get("raw_input", ""))

    valid_categories = {"bug_fix", "enhancement", "breaking_change"}
    # Only collect NEW errors this node produces.
    # Do NOT read state["errors"] — the _merge_errors reducer accumulates
    # across all nodes; passing existing errors back would duplicate them.
    new_errors: list[str] = []

    try:
        user_prompt = build_classifier_prompt(
            raw_input=state["raw_input"],
            input_type_hint=state.get("input_type_hint") or "mixed",
        )
        logger.debug("[%s] prompt built  prompt_chars=%d", NODE, len(user_prompt))

        raw_response = await _call_groq(
            system_prompt=CLASSIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            expect_json=True,
            caller=NODE,
        )

        parsed = _safe_parse_json(raw_response, fallback=[])

        # LLM sometimes returns a single item dict instead of a list of dicts.
        # e.g. {"raw_text": "...", "category": "..."} instead of [{"raw_text": ...}]
        # Wrap it so the loop below always iterates over a list of items.
        if isinstance(parsed, dict):
            logger.debug("[%s] LLM returned single dict → wrapping in list", NODE)
            parsed = [parsed]

        logger.debug("[%s] parsed JSON  type=%s  items=%d",
                     NODE, type(parsed).__name__, len(parsed) if isinstance(parsed, list) else 0)

        classified_items: list[ClassifiedItem] = []
        for item in parsed:
            if not isinstance(item, dict):
                logger.warning("[%s] skipping non-dict item: %r", NODE, item)
                continue
            category = item.get("category", "enhancement")
            if category not in valid_categories:
                logger.warning("[%s] unknown category %r → coerced to enhancement", NODE, category)
                new_errors.append(f"Unknown category '{category}' coerced to enhancement")
                category = "enhancement"

            severity = str(item.get("severity", "unknown")).lower()
            if severity not in ("high", "medium", "low", "unknown"):
                severity = "unknown"

            ci = ClassifiedItem(
                raw_text=str(item.get("raw_text", "")),
                category=category,
                confidence=float(item.get("confidence", 0.75)),
                reasoning=str(item.get("reasoning", "")),
                severity=severity,
            )
            classified_items.append(ci)
            logger.debug("[%s]   item  category=%-16s  conf=%.2f  severity=%-7s  text=%.60r",
                         NODE, ci.category, ci.confidence, ci.severity, ci.raw_text)

        if not classified_items:
            logger.warning("[%s] ⚠️  no items returned — check raw input format", NODE)
            new_errors.append("Classifier returned no items — check raw input format.")

        elapsed = time.perf_counter() - t_start
        logger.info("[%s] ✅ DONE  items=%d  new_errors=%d  elapsed=%.2fs",
                    NODE, len(classified_items), len(new_errors), elapsed)
        return {
            "run_id": state.get("run_id") or str(uuid.uuid4()),
            "classified_items": classified_items,
            "status": "classifying",
            "errors": new_errors,
        }

    except Exception as exc:
        elapsed = time.perf_counter() - t_start
        logger.error("[%s] ❌ FAILED after %.2fs: %s", NODE, elapsed, exc, exc_info=True)
        new_errors.append(f"classify_node error: {exc}")
        return {
            "run_id": state.get("run_id") or str(uuid.uuid4()),
            "classified_items": [],
            "status": "error",
            "errors": new_errors,
        }


# -----------------------------------------------------------------
# NODE 2 — customer_notes_node
# -----------------------------------------------------------------

async def customer_notes_node(state: ReleaseNotesState) -> dict:
    """
    Agent 2 — Customer Notes Writer
    Reads : classified_items, version
    Writes: customer_notes, status
    Runs IN PARALLEL with internal_notes_node.
    Converts classified items into plain-language markdown for customers.
    """
    NODE = "customer_notes_node"
    t_start = time.perf_counter()
    classified_items = state.get("classified_items") or []
    logger.info("[%s] ▶ START  items=%d  version=%r",
                NODE, len(classified_items), state.get("version", ""))
    new_errors: list[str] = []

    try:
        version = state.get("version") or "this release"

        items_json = json.dumps(
            [{"raw_text": i.raw_text, "category": i.category, "confidence": i.confidence}
             for i in classified_items],
            indent=2,
        )
        logger.debug("[%s] items_json chars=%d", NODE, len(items_json))

        user_prompt = build_customer_notes_prompt(
            classified_items_json=items_json,
            version=version,
        )

        customer_notes = await _call_groq(
            system_prompt=CUSTOMER_NOTES_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            expect_json=False,
            caller=NODE,
        )

        elapsed = time.perf_counter() - t_start
        logger.info("[%s] ✅ DONE  output_chars=%d  elapsed=%.2fs", NODE, len(customer_notes), elapsed)
        logger.debug("[%s] output preview: %.120r", NODE, customer_notes)
        return {
            "customer_notes": customer_notes,
            "status": "generating",
            "errors": new_errors,
        }

    except Exception as exc:
        elapsed = time.perf_counter() - t_start
        logger.error("[%s] ❌ FAILED after %.2fs: %s", NODE, elapsed, exc, exc_info=True)
        new_errors.append(f"customer_notes_node error: {exc}")
        return {
            "customer_notes": "_Customer notes could not be generated._",
            "status": "error",
            "errors": new_errors,
        }


# -----------------------------------------------------------------
# NODE 3 — internal_notes_node
# -----------------------------------------------------------------

async def internal_notes_node(state: ReleaseNotesState) -> dict:
    """
    Agent 3 — Internal / Support Notes Writer
    Reads : classified_items, version
    Writes: internal_notes, status
    Runs IN PARALLEL with customer_notes_node.
    Writes technical notes with root cause, risk, affected systems.
    """
    NODE = "internal_notes_node"
    t_start = time.perf_counter()
    classified_items = state.get("classified_items") or []
    logger.info("[%s] ▶ START  items=%d  version=%r",
                NODE, len(classified_items), state.get("version", ""))
    new_errors: list[str] = []

    try:
        version = state.get("version") or "this release"

        # Include confidence + reasoning so low-confidence items
        # get the warning flag the internal prompt instructs
        items_json = json.dumps(
            [{"raw_text": i.raw_text, "category": i.category,
              "confidence": i.confidence, "reasoning": i.reasoning}
             for i in classified_items],
            indent=2,
        )
        logger.debug("[%s] items_json chars=%d  (includes reasoning)", NODE, len(items_json))

        user_prompt = build_internal_notes_prompt(
            classified_items_json=items_json,
            version=version,
            date=date.today().isoformat(),
        )

        internal_notes = await _call_groq(
            system_prompt=INTERNAL_NOTES_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            expect_json=False,
            caller=NODE,
        )

        elapsed = time.perf_counter() - t_start
        logger.info("[%s] ✅ DONE  output_chars=%d  elapsed=%.2fs", NODE, len(internal_notes), elapsed)
        logger.debug("[%s] output preview: %.120r", NODE, internal_notes)
        return {
            "internal_notes": internal_notes,
            "status": "generating",
            "errors": new_errors,
        }

    except Exception as exc:
        elapsed = time.perf_counter() - t_start
        logger.error("[%s] ❌ FAILED after %.2fs: %s", NODE, elapsed, exc, exc_info=True)
        new_errors.append(f"internal_notes_node error: {exc}")
        return {
            "internal_notes": "_Internal notes could not be generated._",
            "status": "error",
            "errors": new_errors,
        }


# -----------------------------------------------------------------
# NODE 4 — highlights_node
# -----------------------------------------------------------------

async def highlights_node(state: ReleaseNotesState) -> dict:
    """
    Agent 4 — Highlights + Risk Scorer
    Reads : classified_items
    Writes: highlights, overall_risk_level, status
    Runs AFTER both notes nodes (fan-in point in the graph).

    Deterministic risk override:
        any breaking_change => always "high" regardless of LLM output.
    This makes risk level auditable and testable independently of the LLM.
    """
    NODE = "highlights_node"
    t_start = time.perf_counter()
    classified_items = state.get("classified_items") or []
    logger.info("[%s] ▶ START (fan-in)  items=%d  customer_notes_chars=%d  internal_notes_chars=%d",
                NODE, len(classified_items),
                len(state.get("customer_notes") or ""),
                len(state.get("internal_notes") or ""))
    new_errors: list[str] = []

    try:
        items_json = json.dumps(
            [{"raw_text": i.raw_text, "category": i.category,
              "confidence": i.confidence, "severity": i.severity}
             for i in classified_items],
            indent=2,
        )

        user_prompt = build_highlights_prompt(classified_items_json=items_json)

        raw_response = await _call_groq(
            system_prompt=HIGHLIGHTS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            expect_json=True,
            caller=NODE,
        )

        parsed = _safe_parse_json(raw_response, fallback={})
        logger.debug("[%s] parsed keys: %s", NODE, list(parsed.keys()) if isinstance(parsed, dict) else type(parsed))

        # Parse highlights list
        raw_highlights = parsed.get("highlights", []) if isinstance(parsed, dict) else []
        highlights: list[HighlightItem] = []

        for h in raw_highlights[:3]:
            if not isinstance(h, dict):
                logger.warning("[%s] skipping non-dict highlight: %r", NODE, h)
                continue
            risk = h.get("risk_level", "low").lower()
            if risk not in ("low", "medium", "high"):
                logger.warning("[%s] invalid risk_level %r → defaulting to low", NODE, risk)
                risk = "low"
            hi = HighlightItem(
                title=str(h.get("title", "Untitled"))[:60],
                summary=str(h.get("summary", "")),
                risk_level=risk,
                risk_score=float(h.get("risk_score", 0.5)),
            )
            highlights.append(hi)
            logger.debug("[%s]   highlight  risk=%-6s  score=%.2f  title=%.50r",
                         NODE, hi.risk_level, hi.risk_score, hi.title)

        # Deterministic risk override — applied in Python, not LLM.
        # Order of precedence (highest wins):
        #   1. Any breaking_change item         → always "high"
        #   2. Any item with severity="high"    → at least "high"
        #   3. Any item with severity="medium"  → at least "medium"
        #   4. LLM's suggested overall_risk_level
        has_breaking     = any(i.category == "breaking_change" for i in classified_items)
        has_high_sev     = any(i.severity == "high"   for i in classified_items)
        has_medium_sev   = any(i.severity == "medium" for i in classified_items)

        llm_risk = "low"
        if isinstance(parsed, dict):
            llm_risk = parsed.get("overall_risk_level", "low").lower()
        if llm_risk not in ("low", "medium", "high"):
            llm_risk = "low"

        if has_breaking or has_high_sev:
            overall_risk_level = "high"
            reason = "breaking_change" if has_breaking else "severity=high in ticket"
            logger.info("[%s] 🔴 risk override → high  reason=%s  (LLM said %r)",
                        NODE, reason, llm_risk)
        elif has_medium_sev and llm_risk == "low":
            overall_risk_level = "medium"
            logger.info("[%s] 🟡 risk override → medium  reason=severity=medium in ticket  (LLM said %r)",
                        NODE, llm_risk)
        else:
            overall_risk_level = llm_risk
            logger.info("[%s] risk from LLM: %s", NODE, llm_risk)

        elapsed = time.perf_counter() - t_start
        logger.info("[%s] ✅ DONE  highlights=%d  overall_risk=%s  elapsed=%.2fs",
                    NODE, len(highlights), overall_risk_level, elapsed)
        return {
            "highlights":         highlights,
            "overall_risk_level": overall_risk_level,
            "status":             "complete",
            "errors":             new_errors,
        }

    except Exception as exc:
        elapsed = time.perf_counter() - t_start
        logger.error("[%s] ❌ FAILED after %.2fs: %s", NODE, elapsed, exc, exc_info=True)
        new_errors.append(f"highlights_node error: {exc}")
        return {
            "highlights":         [],
            "overall_risk_level": "medium",
            "status":             "error",
            "errors":             new_errors,
        }