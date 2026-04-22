# Graph builder implementation
r"""
graph/graph_builder.py
----------------------
Assembles the LangGraph state machine from the 4 agent nodes.

Graph topology:
                        START
                          |
                    classify_node          (Agent 1)
                    /           \
    customer_notes_node    internal_notes_node   (Agents 2 & 3 — PARALLEL)
                    \           /
                    highlights_node        (Agent 4 — fan-in)
                          |
                         END

Key design decisions:

  Parallel fan-out (Agents 2 & 3):
    Both nodes read from classified_items and write to DIFFERENT state
    fields (customer_notes vs internal_notes). LangGraph runs them
    concurrently — halves the wall-clock time for the two LLM calls.

  Fan-in (Agent 4):
    highlights_node only runs after BOTH parallel nodes complete.
    LangGraph guarantees this automatically when two edges converge
    on the same node.

  MemorySaver checkpointer:
    Persists the full state after every node execution.
    Using thread_id = session_id means the same user can:
      - Resume an interrupted run
      - View previous run history
      - Re-generate with the same inputs
    This is the "memory" story for the interview.

  Compiled graph is a module-level singleton (built once, reused across
  all Streamlit reruns). This avoids rebuilding the graph on every request.
"""

import time
import logging

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import ReleaseNotesState

logger = logging.getLogger(__name__)
from graph.nodes import (
    classify_node,
    customer_notes_node,
    internal_notes_node,
    highlights_node,
)


# -----------------------------------------------------------------
# Build the graph
# -----------------------------------------------------------------

def build_graph():
    """
    Construct and compile the LangGraph state machine.

    Returns a compiled graph (CompiledGraph) with MemorySaver attached.
    The compiled graph exposes:
        .ainvoke(initial_state, config)   — async single-run invocation
        .aget_state(config)               — retrieve persisted state
        .aget_state_history(config)       — full run history for a thread

    Call once at startup and reuse the returned object.
    """

    # 1. Declare the graph with our typed state schema
    graph = StateGraph(ReleaseNotesState)

    # 2. Register the 4 agent nodes
    #    Each node is an async function: (state) -> partial_state_dict
    graph.add_node("classify",        classify_node)
    graph.add_node("customer_notes",  customer_notes_node)
    graph.add_node("internal_notes",  internal_notes_node)
    graph.add_node("highlights",      highlights_node)

    # 3. Wire the edges
    #
    #  START → classify
    graph.add_edge(START, "classify")

    #  classify → customer_notes  \
    #                               (parallel fan-out)
    #  classify → internal_notes  /
    graph.add_edge("classify", "customer_notes")
    graph.add_edge("classify", "internal_notes")

    #  customer_notes → highlights  \
    #                                 (fan-in — highlights waits for both)
    #  internal_notes → highlights  /
    graph.add_edge("customer_notes", "highlights")
    graph.add_edge("internal_notes", "highlights")

    #  highlights → END
    graph.add_edge("highlights", END)

    # 4. Attach MemorySaver checkpointer
    #    Saves full state snapshot after every node.
    #    thread_id (= session_id) scopes memory per user session.
    memory = MemorySaver()
    compiled = graph.compile(checkpointer=memory)

    return compiled


# -----------------------------------------------------------------
# Module-level singleton — built once, reused across all requests
# -----------------------------------------------------------------

release_notes_graph = build_graph()


# -----------------------------------------------------------------
# Public helpers used by app.py
# -----------------------------------------------------------------

async def run_pipeline(
    raw_input: str,
    session_id: str,
    version: str = "",
    input_type_hint: str = "mixed",
) -> ReleaseNotesState:
    """
    Run the full pipeline for one generation request.

    Args:
        raw_input      : The raw engineering text from the UI
        session_id     : Browser session ID (used as LangGraph thread_id)
        version        : Optional release version tag e.g. "v2.4.1"
        input_type_hint: "jira_tickets" | "git_commits" | "pr_summaries" | "mixed"

    Returns:
        The final ReleaseNotesState after all 4 nodes have run.
    """
    logger.info(
        "━━━ pipeline START  session=%s  version=%r  input_type=%s  input_chars=%d",
        session_id[:8], version or "—", input_type_hint, len(raw_input),
    )
    logger.debug("pipeline input preview: %.150r", raw_input)

    t_start = time.perf_counter()

    initial_state: ReleaseNotesState = {
        "raw_input":       raw_input,
        "version":         version or "this release",
        "session_id":      session_id,
        "input_type_hint": input_type_hint,
        # Fields written by agents — all None at start
        "classified_items":   None,
        "customer_notes":     None,
        "internal_notes":     None,
        "highlights":         None,
        "overall_risk_level": None,
        "run_id":             None,
        "status":             "pending",
        "errors":             [],
    }

    # thread_id scopes the MemorySaver — one thread per user session
    config = {"configurable": {"thread_id": session_id}}

    final_state = await release_notes_graph.ainvoke(initial_state, config=config)

    elapsed = time.perf_counter() - t_start
    errors  = final_state.get("errors") or []
    logger.info(
        "━━━ pipeline END  status=%s  risk=%s  items=%d  errors=%d  total=%.2fs",
        final_state.get("status"),
        final_state.get("overall_risk_level", "—"),
        len(final_state.get("classified_items") or []),
        len(errors),
        elapsed,
    )
    if errors:
        for e in errors:
            logger.warning("    pipeline error: %s", e)

    return final_state


async def get_run_history(session_id: str) -> list[dict]:
    """
    Retrieve all previous pipeline runs for a given session.

    LangGraph's MemorySaver stores a full state snapshot after every
    node execution. This function returns only the final snapshots
    (status == "complete" or "error") as a list ordered newest-first.

    Used by app.py to display the run history sidebar.

    Returns:
        [
          {
            "run_id":   "uuid",
            "version":  "v2.4.1",
            "status":   "complete",
            "risk":     "high",
            "ts":       "2024-01-15T14:32:00",   # checkpoint timestamp
          },
          ...
        ]
    """
    config = {"configurable": {"thread_id": session_id}}
    history = []

    try:
        async for snapshot in release_notes_graph.aget_state_history(config):
            values = snapshot.values
            # Only surface terminal states
            if values.get("status") in ("complete", "error"):
                history.append({
                    "run_id":  values.get("run_id", "—"),
                    "version": values.get("version", "unknown"),
                    "status":  values.get("status"),
                    "risk":    values.get("overall_risk_level", "—"),
                })
    except Exception:
        pass   # No history yet for this session — return empty list

    return history   # already newest-first from LangGraph