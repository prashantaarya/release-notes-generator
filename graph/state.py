# State management for the graph
"""
graph/state.py
--------------
Defines the single shared state object that flows through the entire
LangGraph pipeline. Every agent node reads from and writes to this state.

Parallel node conflict resolution:
  customer_notes_node and internal_notes_node run in parallel and both
  write to "status" and "errors". LangGraph raises InvalidUpdateError
  if two parallel nodes write to the same key without a reducer.

  Solution: Annotated reducers on shared-write fields:
    - status  : take the "latest" (last write wins via operator replacement)
    - errors  : merge lists from both parallel nodes
"""

from typing import TypedDict, List, Optional, Annotated
from dataclasses import dataclass
import operator


# -----------------------------------------------------------------
# Reducer helpers
# -----------------------------------------------------------------

def _last_value(a, b):
    """Reducer: keep the latest value. Used for status field."""
    return b if b is not None else a

def _merge_errors(a, b):
    """Reducer: merge two error lists. Used for errors field."""
    a = a or []
    b = b or []
    return a + b


# -----------------------------------------------------------------
# Sub-types
# -----------------------------------------------------------------

@dataclass
class ClassifiedItem:
    """
    One atomic engineering change after classification.
    category: "bug_fix" | "enhancement" | "breaking_change"
    confidence: 0.0 to 1.0
    severity: "high" | "medium" | "low" | "unknown"
              Extracted from the ticket if stated (e.g. "Severity: High", "P1").
              "unknown" means the ticket did not state a severity.
    """
    raw_text: str
    category: str
    confidence: float
    reasoning: str
    severity: str = "unknown"


@dataclass
class HighlightItem:
    """
    One of the top-3 most important changes surfaced by Agent 4.
    risk_level: "low" | "medium" | "high"
    risk_score: 0.0 to 1.0
    """
    title: str
    summary: str
    risk_level: str
    risk_score: float


# -----------------------------------------------------------------
# Main state
# -----------------------------------------------------------------

class ReleaseNotesState(TypedDict):
    """
    The single source of truth for one pipeline run.

    Annotated fields use reducers to handle parallel node writes:
      status : _last_value  — keeps latest status string
      errors : _merge_errors — merges error lists from parallel nodes

    Flow of writes:
        User input  ->  raw_input, version, session_id, input_type_hint
        Agent 1     ->  classified_items, run_id, status
        Agent 2     ->  customer_notes, status, errors    (parallel)
        Agent 3     ->  internal_notes, status, errors    (parallel)
        Agent 4     ->  highlights, overall_risk_level, status
    """

    # -- Input fields (set by Streamlit before graph runs) --------
    raw_input:       str
    version:         Optional[str]
    session_id:      str
    input_type_hint: Optional[str]

    # -- Agent 1 output -------------------------------------------
    classified_items: Optional[List[ClassifiedItem]]
    run_id:           Optional[str]

    # -- Agent 2 output -------------------------------------------
    customer_notes: Optional[str]

    # -- Agent 3 output -------------------------------------------
    internal_notes: Optional[str]

    # -- Agent 4 output -------------------------------------------
    highlights:          Optional[List[HighlightItem]]
    overall_risk_level:  Optional[str]

    # -- Shared fields written by parallel nodes ------------------
    # Annotated with reducers to prevent InvalidUpdateError

    status: Annotated[Optional[str], _last_value]
    """
    Pipeline status. Both parallel nodes write this; _last_value keeps latest.
    Values: "pending" | "classifying" | "generating" | "complete" | "error"
    """

    errors: Annotated[Optional[List[str]], _merge_errors]
    """
    Non-fatal errors. Both parallel nodes may append errors; _merge_errors
    combines them into one list in the final state.
    """