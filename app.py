# Main application file
"""
app.py
------
Streamlit UI for the AI-Powered Release Notes Generator.

Layout:
  Sidebar   — API key entry, input type hint, version tag, run history
  Main area — Input textarea, Generate button, output panels

Design aesthetic: Dark editorial / technical dashboard
  - Deep navy/slate background with sharp amber/teal accents
  - Monospace font for inputs, clean sans-serif for output
  - Status progress bar, risk badges, highlight cards
  - Two-column output: Customer vs Internal side by side
  - Copy-to-clipboard buttons on each output panel
"""

import asyncio
import logging
import sys
import streamlit as st
from graph.graph_builder import run_pipeline, get_run_history
from graph.memory import get_session_id, get_run_counter, reset_session
from utils.formatters import markdown_to_html, build_download_filename

# ─────────────────────────────────────────────────────────────────
# Logging setup — must run before any module uses logging
# Outputs to stdout so it appears in the terminal where
# `streamlit run app.py` was launched.
# ─────────────────────────────────────────────────────────────────

def _setup_logging():
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s | %(message)s"
    datefmt = "%H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))

    root = logging.getLogger()
    # Only configure once (Streamlit re-runs this file on every interaction)
    if not root.handlers:
        root.addHandler(handler)

    root.setLevel(logging.WARNING)          # silence noisy third-party libs

    # Set DEBUG on our own modules so every trace line shows
    for name in ("graph.nodes", "graph.graph_builder", "graph.state", "app"):
        logging.getLogger(name).setLevel(logging.DEBUG)

_setup_logging()

# ─────────────────────────────────────────────────────────────────
# Page config — must be first Streamlit call
# ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Release Notes Generator",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Custom CSS — dark editorial theme
# ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Sora:wght@300;400;600;700&display=swap');

/* ── Root tokens ─────────────────────────────────────────── */
:root {
  --bg:        #0d1117;
  --bg2:       #161b22;
  --bg3:       #21262d;
  --border:    #30363d;
  --text:      #e6edf3;
  --muted:     #8b949e;
  --amber:     #f0a429;
  --teal:      #2dd4bf;
  --coral:     #f87171;
  --green:     #4ade80;
  --purple:    #a78bfa;
}

/* ── Global ──────────────────────────────────────────────── */
html, body, [class*="css"] {
  font-family: "Sora", sans-serif !important;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}

/* ── Hide Streamlit chrome ───────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; max-width: 1400px !important; }

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background-color: var(--bg2) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Inputs ──────────────────────────────────────────────── */
textarea, input[type="text"], input[type="password"] {
  font-family: "JetBrains Mono", monospace !important;
  background-color: var(--bg3) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  color: var(--text) !important;
  font-size: 0.82rem !important;
}
textarea:focus, input:focus {
  border-color: var(--amber) !important;
  box-shadow: 0 0 0 2px rgba(240,164,41,0.15) !important;
}

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button {
  font-family: "Sora", sans-serif !important;
  font-weight: 600 !important;
  border-radius: 6px !important;
  border: none !important;
  transition: all 0.15s ease !important;
}
.stButton > button:hover { transform: translateY(-1px); opacity: 0.92; }

/* Primary generate button */
div[data-testid="stButton"]:first-of-type > button {
  background: linear-gradient(135deg, var(--amber), #e08c1a) !important;
  color: #0d1117 !important;
  font-size: 0.95rem !important;
  padding: 0.55rem 2rem !important;
}

/* ── Panel cards ─────────────────────────────────────────── */
.panel-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1rem;
}
.panel-header {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.85rem;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--border);
}
.panel-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  padding: 0.18rem 0.55rem;
  border-radius: 4px;
}
.label-customer { background: rgba(45,212,191,0.15); color: var(--teal); border: 1px solid rgba(45,212,191,0.3); }
.label-internal { background: rgba(248,113,113,0.15); color: var(--coral); border: 1px solid rgba(248,113,113,0.3); }

/* ── Risk badges ─────────────────────────────────────────── */
.risk-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.2rem 0.65rem;
  border-radius: 20px;
}
.risk-high   { background: rgba(248,113,113,0.15); color: var(--coral);  border: 1px solid rgba(248,113,113,0.35); }
.risk-medium { background: rgba(240,164,41,0.15);  color: var(--amber);  border: 1px solid rgba(240,164,41,0.35);  }
.risk-low    { background: rgba(74,222,128,0.15);  color: var(--green);  border: 1px solid rgba(74,222,128,0.35);  }

/* ── Highlight cards ─────────────────────────────────────── */
.highlight-card {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-left: 3px solid var(--amber);
  border-radius: 8px;
  padding: 0.75rem 1rem;
  margin-bottom: 0.6rem;
}
.highlight-title { font-weight: 700; font-size: 0.85rem; margin-bottom: 0.2rem; }
.highlight-summary { font-size: 0.8rem; color: var(--muted); line-height: 1.5; }

/* ── Classified items ────────────────────────────────────── */
.classified-item {
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
  padding: 0.5rem 0.75rem;
  background: var(--bg3);
  border-radius: 6px;
  margin-bottom: 0.4rem;
  font-size: 0.78rem;
}
.cat-badge {
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  padding: 0.15rem 0.5rem;
  border-radius: 3px;
  white-space: nowrap;
  flex-shrink: 0;
  margin-top: 1px;
}
.cat-bug     { background: rgba(248,113,113,0.2); color: var(--coral); }
.cat-enhance { background: rgba(45,212,191,0.2);  color: var(--teal);  }
.cat-break   { background: rgba(167,139,250,0.2); color: var(--purple); }

/* ── Progress steps ──────────────────────────────────────── */
.step-bar {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.75rem;
  color: var(--muted);
  margin-bottom: 0.75rem;
}
.step-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
.step-active { background: var(--amber); box-shadow: 0 0 6px var(--amber); }
.step-done   { background: var(--green); }
.step-idle   { background: var(--border); }

/* ── Section header ──────────────────────────────────────── */
.section-title {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.6rem;
}

/* ── Markdown output ─────────────────────────────────────── */
.output-md {
  font-family: "Sora", sans-serif;
  font-size: 0.83rem;
  line-height: 1.7;
  color: var(--text);
}
.output-md h2 { font-size: 1.05rem; color: var(--amber); margin: 0.8rem 0 0.5rem; }
.output-md h3 { font-size: 0.9rem;  color: var(--teal);  margin: 0.6rem 0 0.35rem; }
.output-md li { margin-bottom: 0.25rem; }
.output-md strong { color: var(--text); }
.output-md em { color: var(--muted); }

/* ── Selectbox / radio ────────────────────────────────────── */
[data-baseweb="select"] div,
[data-baseweb="select"] input { background: var(--bg3) !important; color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────

def risk_badge_html(level: str) -> str:
    icons = {"high": "🔴", "medium": "🟡", "low": "🟢"}
    icon  = icons.get(level or "low", "⚪")
    css   = f"risk-{level or 'low'}"
    return f'<span class="risk-badge {css}">{icon} {(level or "unknown").upper()}</span>'


def cat_badge_html(category: str) -> str:
    labels = {
        "bug_fix":        ("BUG FIX",     "cat-bug"),
        "enhancement":    ("ENHANCEMENT", "cat-enhance"),
        "breaking_change":("BREAKING",    "cat-break"),
    }
    label, css = labels.get(category, (category.upper(), "cat-bug"))
    return f'<span class="cat-badge {css}">{label}</span>'


def render_markdown(md: str):
    """Render markdown inside our styled container."""
    import re
    # Convert markdown headings and bullets to styled HTML
    html = md
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    html = re.sub(r'\*(.+?)\*', r'<em>\1</em>', html)
    html = re.sub(r'_(.+?)_', r'<em>\1</em>', html)
    html = re.sub(r'⚠️', r'<span style="color:#f0a429">⚠️</span>', html)
    html = html.replace("\n", "<br>")
    st.markdown(f'<div class="output-md">{html}</div>', unsafe_allow_html=True)


def run_async(coro):
    """Run an async coroutine from Streamlit's sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown('''
        <div style="padding: 0.5rem 0 1.2rem;">
          <div style="font-size:1.3rem; font-weight:700; letter-spacing:-0.02em;">
            📋 Release Notes
          </div>
          <div style="font-size:0.72rem; color:#8b949e; margin-top:0.2rem; letter-spacing:0.05em;">
            AI-POWERED GENERATOR
          </div>
        </div>
        ''', unsafe_allow_html=True)

        # ── API Key ───────────────────────────────────────────
        st.markdown('<div class="section-title">Configuration</div>', unsafe_allow_html=True)

        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get your free key at console.groq.com",
            key="groq_api_key_input",
        )
        if api_key:
            import os
            os.environ["GROQ_API_KEY"] = api_key
            st.success("API key set ✓", icon="🔑")
        else:
            st.warning("Enter your Groq API key to generate", icon="⚠️")

        st.divider()

        # ── Release settings ──────────────────────────────────
        st.markdown('<div class="section-title">Release Settings</div>', unsafe_allow_html=True)

        version = st.text_input(
            "Version tag",
            placeholder="e.g. v2.4.1",
            key="version_input",
            help="Optional — appears in note headers",
        )

        input_type = st.selectbox(
            "Input type",
            options=["mixed", "jira_tickets", "git_commits", "pr_summaries"],
            format_func=lambda x: {
                "mixed":        "🔀 Mixed (auto-detect)",
                "jira_tickets": "🎫 Jira tickets",
                "git_commits":  "📦 Git commits",
                "pr_summaries": "🔀 PR summaries",
            }[x],
            key="input_type",
        )

        st.divider()

        # ── Run history ───────────────────────────────────────
        st.markdown('<div class="section-title">Session History</div>', unsafe_allow_html=True)

        session_id = get_session_id()
        st.caption(f"Session: `{session_id[:8]}...`")

        if st.button("🔄 New Session", use_container_width=True):
            reset_session()
            st.rerun()

        # Show history entries
        if "run_history" in st.session_state and st.session_state.run_history:
            for entry in st.session_state.run_history[-5:][::-1]:
                risk_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(entry.get("risk",""), "⚪")
                st.markdown(
                    f'''<div style="padding:0.4rem 0.6rem; background:#21262d;
                    border-radius:5px; margin-bottom:0.3rem; font-size:0.75rem; border-left: 2px solid #30363d;">
                    <span style="font-weight:600">{entry.get("version","—")}</span>
                    <span style="color:#8b949e; margin-left:0.4rem;">{risk_icon} {entry.get("risk","—").upper()}</span>
                    </div>''',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No runs yet this session.")

    return version, input_type


# ─────────────────────────────────────────────────────────────────
# Main area — input form
# ─────────────────────────────────────────────────────────────────

EXAMPLE_INPUT = """PROJ-441: Fixed null pointer exception in auth middleware triggered when
session expires during active checkout flow. Root cause: race condition
between token refresh and order finalization threads.

feat: Add CSV export button to all report views. Users can now download
any report as a spreadsheet directly from the Reports page.

BREAKING CHANGE: The /api/v1/users endpoint has been removed. All
integrations must migrate to /api/v2/users. The v2 endpoint returns
the same data with an additional 'metadata' field.

fix: Dashboard charts now render correctly on Safari 16+. The WebGL
renderer was falling back incorrectly on M-series Macs."""


def render_input_area():
    st.markdown('''
    <div style="margin-bottom: 1.25rem;">
      <h1 style="font-size:1.6rem; font-weight:700; letter-spacing:-0.03em; margin:0 0 0.3rem;">
        AI Release Notes Generator
      </h1>
      <p style="color:#8b949e; font-size:0.85rem; margin:0;">
        Paste engineering artifacts below — Jira tickets, git commits, or PR summaries.
        The pipeline classifies each change and generates two tailored outputs.
      </p>
    </div>
    ''', unsafe_allow_html=True)

    col_input, col_hint = st.columns([3, 1])

    with col_input:
        raw_input = st.text_area(
            "Engineering artifacts",
            placeholder=EXAMPLE_INPUT,
            height=220,
            key="raw_input",
            label_visibility="collapsed",
        )

    with col_hint:
        st.markdown('''
        <div class="panel-card" style="height:100%; font-size:0.75rem; color:#8b949e;">
          <div style="font-weight:700; color:#e6edf3; margin-bottom:0.6rem;">Accepted formats</div>
          <div style="margin-bottom:0.4rem;">🎫 <strong>Jira tickets</strong><br>
            <span style="font-family:monospace; font-size:0.7rem;">PROJ-123: description</span>
          </div>
          <div style="margin-bottom:0.4rem;">📦 <strong>Git commits</strong><br>
            <span style="font-family:monospace; font-size:0.7rem;">feat: / fix: / BREAKING:</span>
          </div>
          <div>🔀 <strong>PR summaries</strong><br>
            <span style="font-family:monospace; font-size:0.7rem;">free-form PR description</span>
          </div>
        </div>
        ''', unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([1, 1, 4])
    with btn_col1:
        generate = st.button("⚡ Generate Notes", type="primary", use_container_width=True)
    with btn_col2:
        if st.button("📋 Load Example", use_container_width=True):
            st.session_state["raw_input"] = EXAMPLE_INPUT
            st.rerun()

    return raw_input, generate


# ─────────────────────────────────────────────────────────────────
# Progress indicator
# ─────────────────────────────────────────────────────────────────

def render_progress(status: str):
    steps = [
        ("pending",     "Waiting"),
        ("classifying", "Classifying changes"),
        ("generating",  "Generating notes (parallel)"),
        ("complete",    "Complete"),
    ]
    bar_html = '<div class="step-bar">'
    for i, (s, label) in enumerate(steps):
        statuses = [st_[0] for st_ in steps]
        curr_idx = statuses.index(status) if status in statuses else 0
        if i < curr_idx:
            dot = 'step-done'
        elif i == curr_idx:
            dot = 'step-active'
        else:
            dot = 'step-idle'
        bar_html += f'<span class="step-dot {dot}"></span><span>{label}</span>'
        if i < len(steps) - 1:
            bar_html += '<span style="color:#30363d; margin:0 0.1rem;">──</span>'
    bar_html += '</div>'
    st.markdown(bar_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Output panels
# ─────────────────────────────────────────────────────────────────

def render_highlights(final_state: dict):
    highlights = final_state.get("highlights") or []
    risk       = final_state.get("overall_risk_level") or "low"

    if not highlights:
        return

    st.markdown('<div class="section-title" style="margin-top:1.5rem;">Top Highlights</div>',
                unsafe_allow_html=True)

    h_col1, h_col2, h_col3, risk_col = st.columns([2, 2, 2, 1])

    cols = [h_col1, h_col2, h_col3]
    for i, h in enumerate(highlights[:3]):
        with cols[i]:
            left_color = {"high": "#f87171", "medium": "#f0a429", "low": "#2dd4bf"}.get(h.risk_level, "#2dd4bf")
            st.markdown(f'''
            <div style="background:#161b22; border:1px solid #30363d;
              border-left:3px solid {left_color}; border-radius:8px;
              padding:0.7rem 0.9rem; height:100%;">
              <div style="font-weight:700; font-size:0.82rem; margin-bottom:0.25rem;">
                {h.title}
              </div>
              <div style="font-size:0.75rem; color:#8b949e; line-height:1.5; margin-bottom:0.5rem;">
                {h.summary}
              </div>
              {risk_badge_html(h.risk_level)}
            </div>
            ''', unsafe_allow_html=True)

    with risk_col:
        st.markdown(f'''
        <div style="background:#161b22; border:1px solid #30363d; border-radius:8px;
          padding:0.7rem 0.9rem; text-align:center; height:100%;
          display:flex; flex-direction:column; align-items:center; justify-content:center;">
          <div style="font-size:0.65rem; font-weight:700; letter-spacing:0.1em;
            text-transform:uppercase; color:#8b949e; margin-bottom:0.4rem;">
            Release Risk
          </div>
          {risk_badge_html(risk)}
        </div>
        ''', unsafe_allow_html=True)


def render_classified_items(final_state: dict):
    items = final_state.get("classified_items") or []
    if not items:
        return

    with st.expander(f"🔍 Classified changes ({len(items)} items)", expanded=False):
        for item in items:
            conf_pct = int(item.confidence * 100)
            conf_color = "#4ade80" if item.confidence >= 0.85 else "#f0a429" if item.confidence >= 0.70 else "#f87171"
            st.markdown(f'''
            <div class="classified-item">
              {cat_badge_html(item.category)}
              <div style="flex:1;">
                <div style="font-size:0.78rem; line-height:1.4;">{item.raw_text}</div>
                <div style="font-size:0.68rem; color:#8b949e; margin-top:0.2rem;">
                  {item.reasoning}
                  <span style="margin-left:0.6rem; color:{conf_color}; font-weight:600;">
                    {conf_pct}% confidence
                  </span>
                </div>
              </div>
            </div>
            ''', unsafe_allow_html=True)


def render_output_panels(final_state: dict):
    customer_notes = final_state.get("customer_notes") or ""
    internal_notes = final_state.get("internal_notes") or ""
    version        = final_state.get("version") or ""
    doc_title      = f"Release Notes {version}".strip()

    st.markdown('<div style="margin-top:1.25rem;"></div>', unsafe_allow_html=True)
    out_col1, out_col2 = st.columns(2)

    with out_col1:
        st.markdown('''
        <div class="panel-card">
          <div class="panel-header">
            <span class="panel-label label-customer">👥 Customer-facing</span>
            <span style="font-size:0.72rem; color:#8b949e; margin-left:auto;">
              Plain language · benefit-focused
            </span>
          </div>
        </div>
        ''', unsafe_allow_html=True)
        render_markdown(customer_notes)
        st.code(customer_notes, language="markdown")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="⬇ Download .md",
                data=customer_notes,
                file_name=build_download_filename(version, "customer", "md"),
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="⬇ Download .html",
                data=markdown_to_html(customer_notes, doc_title, audience="customer"),
                file_name=build_download_filename(version, "customer", "html"),
                mime="text/html",
                use_container_width=True,
            )

    with out_col2:
        st.markdown('''
        <div class="panel-card">
          <div class="panel-header">
            <span class="panel-label label-internal">🔧 Internal · Support</span>
            <span style="font-size:0.72rem; color:#8b949e; margin-left:auto;">
              Technical · risk-aware · actionable
            </span>
          </div>
        </div>
        ''', unsafe_allow_html=True)
        render_markdown(internal_notes)
        st.code(internal_notes, language="markdown")

        dl3, dl4 = st.columns(2)
        with dl3:
            st.download_button(
                label="⬇ Download .md",
                data=internal_notes,
                file_name=build_download_filename(version, "internal", "md"),
                mime="text/markdown",
                use_container_width=True,
            )
        with dl4:
            st.download_button(
                label="⬇ Download .html",
                data=markdown_to_html(internal_notes, doc_title, audience="internal"),
                file_name=build_download_filename(version, "internal", "html"),
                mime="text/html",
                use_container_width=True,
            )


def render_errors(final_state: dict):
    errors = final_state.get("errors") or []
    if errors:
        with st.expander(f"⚠️ {len(errors)} warning(s)", expanded=False):
            for e in errors:
                st.warning(e)


# ─────────────────────────────────────────────────────────────────
# Main app entrypoint
# ─────────────────────────────────────────────────────────────────

def main():
    version, input_type = render_sidebar()
    raw_input, generate = render_input_area()

    # Restore last result on re-render
    if "last_result" in st.session_state:
        final = st.session_state.last_result
        render_progress(final.get("status", "complete"))
        render_highlights(final)
        render_classified_items(final)
        render_output_panels(final)
        render_errors(final)

    if generate:
        if not raw_input or not raw_input.strip():
            st.error("Please paste some engineering artifacts before generating.")
            return

        import os
        if not os.getenv("GROQ_API_KEY"):
            st.error("Please enter your Groq API key in the sidebar.")
            return

        session_id = get_session_id()

        # Show running state
        with st.spinner(""):
            status_placeholder = st.empty()
            status_placeholder.markdown('<div class="step-bar"><span class="step-dot step-active"></span>Running pipeline...</div>', unsafe_allow_html=True)

            try:
                final = run_async(run_pipeline(
                    raw_input=raw_input.strip(),
                    session_id=session_id,
                    version=version.strip() if version else "",
                    input_type_hint=input_type,
                ))

                # Persist result and history
                st.session_state.last_result = final

                if "run_history" not in st.session_state:
                    st.session_state.run_history = []
                st.session_state.run_history.append({
                    "version": final.get("version", "—"),
                    "status":  final.get("status"),
                    "risk":    final.get("overall_risk_level", "—"),
                    "run_id":  final.get("run_id"),
                })

                status_placeholder.empty()
                st.rerun()

            except Exception as exc:
                status_placeholder.empty()
                st.error(f"Pipeline error: {exc}")
                st.info("Check your Groq API key and try again.")


if __name__ == "__main__":
    main()