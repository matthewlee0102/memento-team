"""Streamlit visualization of a Gaussian Squeeze episode.

Run:  uv run --group viz streamlit run viz/app.py
Or:   uv run --group viz streamlit run viz/app.py -- --workspace workspace/gs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ── Arg parsing ──────────────────────────────────────────────────────────


def _parse_cli_args() -> Path:
    """Pull --workspace from argv after Streamlit's own args."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="workspace/gs")
    args, _ = parser.parse_known_args(sys.argv)
    return Path(args.workspace).resolve()


# ── Loaders ──────────────────────────────────────────────────────────────


_RECORD_RE = re.compile(
    r"x=(?P<x>-?\d+(?:\.\d+)?)\s+"
    r"reward=(?P<reward>-?\d+(?:\.\d+)?)\s+"
    r"tau=(?P<tau>\[[^\]]*\])\s+"
    r"actions=(?P<actions>\[[^\]]*\])"
)


def _parse_list(s: str, cast=float) -> list:
    return [cast(x.strip()) for x in s.strip("[]").split(",") if x.strip()]


@st.cache_data(show_spinner=False)
def load_orch_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    text = path.read_text(encoding="utf-8")
    rows = []
    section_re = re.compile(r"^## (GS t=\d+.*)$", re.MULTILINE)
    headers = list(section_re.finditer(text))
    for i, h in enumerate(headers):
        body = text[h.end(): headers[i + 1].start() if i + 1 < len(headers) else len(text)]
        m = _RECORD_RE.search(body)
        if not m:
            continue
        rows.append({
            "header": h.group(1),
            "t": int(re.search(r"t=(\d+)", h.group(1)).group(1)),
            "x": int(round(float(m["x"]))),
            "reward": float(m["reward"]),
            "tau": _parse_list(m["tau"], float),
            "actions": _parse_list(m["actions"], int),
        })
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_trace(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    records = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        rec["call_idx"] = i
        records.append(rec)
    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def load_markdown(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


# ── Rendering ────────────────────────────────────────────────────────────


def section_overview(orch: pd.DataFrame):
    st.subheader("Episode summary")
    if orch.empty:
        st.info("No orchestrator log found yet. Run `uv run python scripts/gs_smoke.py` first.")
        return
    n_agents = len(orch.iloc[0]["actions"])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Timesteps", len(orch))
    col2.metric("N agents", n_agents)
    col3.metric("Mean reward", f"{orch['reward'].mean():.2f}")
    col4.metric("Last x", int(orch.iloc[-1]["x"]))


def section_reward_curve(orch: pd.DataFrame):
    if orch.empty:
        return
    st.subheader("Reward curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=orch["t"], y=orch["reward"], mode="lines+markers", name="reward"))
    fig.add_trace(go.Scatter(x=orch["t"], y=orch["x"], mode="lines+markers", name="x (sum)", yaxis="y2"))
    fig.update_layout(
        xaxis_title="timestep",
        yaxis=dict(title="reward"),
        yaxis2=dict(title="x", overlaying="y", side="right"),
        height=320,
        margin=dict(l=40, r=40, t=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)


def section_per_agent_actions(orch: pd.DataFrame):
    if orch.empty:
        return
    st.subheader("Per-agent τ vs action")
    n = len(orch.iloc[0]["actions"])
    long_rows = []
    for _, row in orch.iterrows():
        for i in range(n):
            long_rows.append({"t": row["t"], "agent": f"agent_{i}", "tau": row["tau"][i], "action": row["actions"][i]})
    long = pd.DataFrame(long_rows)
    fig = go.Figure()
    for agent in sorted(long["agent"].unique()):
        sub = long[long["agent"] == agent]
        fig.add_trace(go.Scatter(x=sub["t"], y=sub["tau"], mode="lines", name=f"τ {agent}", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=sub["t"], y=sub["action"], mode="lines+markers", name=f"a {agent}"))
    fig.update_layout(
        xaxis_title="timestep",
        yaxis_title="value",
        height=320,
        margin=dict(l=40, r=40, t=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)


def section_timestep_table(orch: pd.DataFrame):
    if orch.empty:
        return
    st.subheader("Timesteps")
    view = orch.copy()
    view["tau"] = view["tau"].apply(lambda v: "[" + ", ".join(f"{x:.2f}" for x in v) + "]")
    view["actions"] = view["actions"].apply(str)
    view["reward"] = view["reward"].apply(lambda r: f"{r:.3f}")
    st.dataframe(view[["t", "x", "reward", "tau", "actions"]], use_container_width=True, hide_index=True)


def section_llm_trace(trace: pd.DataFrame):
    st.subheader("LLM call trace")
    if trace.empty:
        st.info("No LLM trace found.")
        return
    tags = sorted(trace["tag"].dropna().unique())
    selected_tags = st.multiselect("Filter by tag", tags, default=tags)
    filtered = trace[trace["tag"].isin(selected_tags)].reset_index(drop=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total calls", len(filtered))
    col2.metric("Median latency (ms)", int(filtered["latency_ms"].median()) if not filtered.empty else 0)
    col3.metric("Max latency (ms)", int(filtered["latency_ms"].max()) if not filtered.empty else 0)

    # Latency timeline
    fig = go.Figure()
    for tag in selected_tags:
        sub = filtered[filtered["tag"] == tag]
        fig.add_trace(go.Scatter(
            x=sub["call_idx"], y=sub["latency_ms"],
            mode="markers", name=tag,
            hovertemplate="call %{x}<br>latency %{y}ms<br>tag "+tag,
        ))
    fig.update_layout(
        xaxis_title="call index", yaxis_title="latency (ms)",
        height=240, margin=dict(l=40, r=40, t=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Expandable per-call detail
    max_show = st.slider("Show last N calls", 5, min(len(filtered), 200), min(30, len(filtered)))
    for _, row in filtered.tail(max_show).iterrows():
        error_badge = "🔴" if row.get("error") else "🟢"
        header = f"{error_badge} call {row['call_idx']:>3}  [{row['tag']}]  {row['latency_ms']}ms"
        with st.expander(header):
            if row.get("error"):
                st.error(row["error"])
            st.markdown("**Input messages**")
            for m in (row.get("messages") or []):
                with st.container():
                    st.caption(f"role: {m.get('role', '?')}")
                    st.code(m.get("content", ""), language=None)
            st.markdown("**Response**")
            st.code(row.get("response", ""), language=None)


def section_orchestrator_decisions(trace: pd.DataFrame):
    st.subheader("Orchestrator decompose decisions")
    if trace.empty:
        return
    orch_calls = trace[trace["tag"] == "orchestrator"].reset_index(drop=True)
    if orch_calls.empty:
        st.info("No orchestrator calls in trace.")
        return
    rows = []
    for i, row in orch_calls.iterrows():
        resp = row.get("response") or ""
        parsed = _try_extract_json(resp)
        rows.append({
            "call": row["call_idx"],
            "mu_hat": parsed.get("mu_hat") if parsed else None,
            "tau": parsed.get("tau") if parsed else None,
            "reasoning": parsed.get("reasoning") if parsed else None,
            "latency_ms": row["latency_ms"],
        })
    df = pd.DataFrame(rows)
    view = df.copy()
    view["tau"] = view["tau"].apply(lambda v: str(v) if v else "")
    view["reasoning"] = view["reasoning"].apply(lambda r: (r or "")[:200])
    st.dataframe(view, use_container_width=True, hide_index=True)


def _try_extract_json(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    # naive: first { to last }
    l, r = s.find("{"), s.rfind("}")
    if l < 0 or r < 0 or r < l:
        return None
    try:
        return json.loads(s[l:r + 1])
    except json.JSONDecodeError:
        return None


def section_agent_scratches(workspace: Path):
    st.subheader("Agent scratches")
    files = sorted(workspace.glob(".agent-*.md"))
    if not files:
        st.info("No agent scratch files found.")
        return
    tabs = st.tabs([f.stem.replace(".", "") for f in files])
    for tab, f in zip(tabs, files):
        with tab:
            text = load_markdown(f)
            if text.strip():
                st.markdown(text)
            else:
                st.caption("(empty)")


# ── Overcooked-specific sections ─────────────────────────────────────────


@st.cache_data(show_spinner=False)
def load_game_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(records)


_CELL_EMOJI = {
    0: "  ",    # EMPTY
    1: "██",    # WALL
    2: "🎯",   # GOAL
    3: "🍲",   # POT
    4: "🍽️",   # PLATE_PILE
    5: "🧅",   # INGREDIENT_PILE
}


def _render_oc_frame(frame: dict) -> str:
    """Render one game_log frame as an ASCII/emoji kitchen grid."""
    agents = {(a["x"], a["y"]): a for a in frame.get("agents", [])}
    lines = []
    # We don't have grid data in game_log; show agent positions + pots textually
    agent_lines = []
    for a in frame.get("agents", []):
        hold = a.get("holding") or "empty"
        d = a.get("dir", "?")
        emoji = "🧑" if a["id"] == 0 else "👩"
        agent_lines.append(f"  {emoji} Agent {a['id']}: ({a['x']},{a['y']}){d} holding={hold}")

    pot_lines = []
    for i, p in enumerate(frame.get("pots", [])):
        if p.get("cooked"):
            pot_lines.append(f"  🍲 Pot {i}: READY")
        elif p.get("cooking_timer", -1) > 0:
            pot_lines.append(f"  🍲 Pot {i}: cooking ({p['cooking_timer']} left)")
        elif p.get("ingredients", 0) > 0:
            pot_lines.append(f"  🍲 Pot {i}: {p['ingredients']}/3 ingredients")
        else:
            pot_lines.append(f"  🍲 Pot {i}: empty")

    event = frame.get("event", "")
    event_line = f"  Event: {event}" if event else ""
    return "\n".join([
        f"Step {frame.get('step', '?')}  Score {frame.get('score', 0)}",
    ] + agent_lines + pot_lines + ([event_line] if event_line else []))


def section_overcooked_replay(game_log: pd.DataFrame):
    st.subheader("Kitchen Replay")
    if game_log.empty:
        st.info("No game_log.jsonl found. Run the Overcooked smoke to generate it.")
        return

    frame_idx = st.slider("Frame", 0, len(game_log) - 1, 0)
    frame = game_log.iloc[frame_idx].to_dict()
    st.code(_render_oc_frame(frame), language=None)

    # Score over time
    if "score" in game_log.columns and "step" in game_log.columns:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=game_log["step"], y=game_log["score"],
                                 mode="lines+markers", name="score"))
        fig.update_layout(xaxis_title="game step", yaxis_title="score",
                          height=250, margin=dict(l=40, r=40, t=20, b=40))
        st.plotly_chart(fig, use_container_width=True)


def section_oc_orchestrator(trace: pd.DataFrame):
    st.subheader("Orchestrator Decisions")
    if trace.empty:
        return
    orch_calls = trace[trace["tag"] == "orchestrator"].reset_index(drop=True)
    if orch_calls.empty:
        st.info("No orchestrator calls in trace.")
        return
    for i, row in orch_calls.iterrows():
        resp = row.get("response", "")
        parsed = _try_extract_json(resp)
        with st.expander(f"Plan #{i} ({row.get('latency_ms', '?')}ms)"):
            if parsed and "assignments" in parsed:
                for a in parsed["assignments"]:
                    st.markdown(f"- **Agent {a.get('agent_id', '?')}**: {a.get('role', '?')} — {a.get('detail', '')}")
                if parsed.get("reasoning"):
                    st.caption(f"Reasoning: {parsed['reasoning']}")
            else:
                st.code(resp[:500], language=None)

            # Show input (state text sent to orchestrator)
            msgs = row.get("messages", [])
            if msgs:
                last_user = [m for m in msgs if m.get("role") == "user"]
                if last_user:
                    with st.container():
                        st.caption("Input state:")
                        st.code(last_user[-1].get("content", "")[:800], language=None)


def section_oc_worker_actions(trace: pd.DataFrame):
    st.subheader("Worker Actions")
    if trace.empty:
        return
    worker_calls = trace[trace["tag"].str.startswith("worker_", na=False)].reset_index(drop=True)
    if worker_calls.empty:
        st.info("No worker calls.")
        return

    tags = sorted(worker_calls["tag"].unique())
    selected = st.multiselect("Filter workers", tags, default=tags)
    filtered = worker_calls[worker_calls["tag"].isin(selected)]

    max_show = st.slider("Show last N worker calls", 5, min(len(filtered), 100), min(20, len(filtered)))
    for _, row in filtered.tail(max_show).iterrows():
        resp = row.get("response", "")
        parsed = _try_extract_json(resp)
        action_desc = ""
        if parsed:
            if "action" in parsed:
                tool = parsed["action"].get("tool", "?")
                args = parsed["action"].get("args", {})
                action_desc = f"→ {tool}({json.dumps(args)})"
            elif "final" in parsed:
                action_desc = f"→ FINAL: {parsed['final']}"
            thought = parsed.get("thought", "")[:100]
        else:
            thought = resp[:100]

        header = f"[{row['tag']}] {row.get('latency_ms', '?')}ms  {action_desc}"
        with st.expander(header):
            if thought:
                st.caption(f"Thought: {thought}")
            st.markdown("**Response:**")
            st.code(resp[:500], language=None)
            # Input
            msgs = row.get("messages", [])
            if msgs and len(msgs) >= 2:
                st.markdown("**Task brief:**")
                st.code(msgs[1].get("content", "")[:500], language=None)


# ── Main ─────────────────────────────────────────────────────────────────


def _detect_scenario(workspace: Path) -> str:
    """Auto-detect whether workspace is GS or Overcooked."""
    if (workspace / "game_log.jsonl").exists():
        return "overcooked"
    orch_log = workspace / ".orchestrator-log.md"
    if orch_log.exists():
        text = orch_log.read_text(encoding="utf-8")[:500]
        if "GS t=" in text:
            return "gs"
        if "OC step=" in text:
            return "overcooked"
    return "gs"


def main() -> None:
    st.set_page_config(page_title="Bilevel Viz", layout="wide")
    workspace_default = _parse_cli_args()

    st.sidebar.header("Workspace")
    workspace = Path(st.sidebar.text_input("path", str(workspace_default)))
    st.sidebar.caption("Change and press Enter to re-point.")
    if st.sidebar.button("Clear cache & reload"):
        st.cache_data.clear()
        st.rerun()

    scenario = _detect_scenario(workspace)
    trace = load_trace(workspace / "llm_trace.jsonl")

    if scenario == "overcooked":
        st.title("Overcooked — Episode Visualization")
        st.caption(f"Reading from `{workspace}`")

        game_log = load_game_log(workspace / "game_log.jsonl")
        section_overcooked_replay(game_log)
        section_oc_orchestrator(trace)
        section_oc_worker_actions(trace)
        section_agent_scratches(workspace)
        section_llm_trace(trace)
    else:
        st.title("Gaussian Squeeze — Episode Visualization")
        st.caption(f"Reading from `{workspace}`")

        orch = load_orch_log(workspace / ".orchestrator-log.md")
        section_overview(orch)
        c1, c2 = st.columns(2)
        with c1:
            section_reward_curve(orch)
        with c2:
            section_per_agent_actions(orch)

        section_timestep_table(orch)
        section_orchestrator_decisions(trace)
        section_agent_scratches(workspace)
        section_llm_trace(trace)


if __name__ == "__main__":
    main()
