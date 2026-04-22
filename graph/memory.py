"""Session-scoped helpers used by the Streamlit UI."""

import uuid

import streamlit as st


def get_session_id() -> str:
	"""Return a stable session ID for the current browser session."""
	if "session_id" not in st.session_state:
		st.session_state.session_id = str(uuid.uuid4())
	return st.session_state.session_id


def get_run_counter() -> int:
	"""Return how many runs happened in this session."""
	if "run_counter" not in st.session_state:
		st.session_state.run_counter = 0
	return st.session_state.run_counter


def reset_session() -> None:
	"""Reset UI state and issue a new session ID."""
	for key in ("run_history", "last_result", "raw_input", "run_counter"):
		if key in st.session_state:
			del st.session_state[key]
	st.session_state.session_id = str(uuid.uuid4())
