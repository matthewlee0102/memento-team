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


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(page_title="GS Episode Viz", layout="wide")
    workspace_default = _parse_cli_args()

    st.sidebar.header("Workspace")
    workspace = Path(st.sidebar.text_input("path", str(workspace_default)))
    st.sidebar.caption("Change and press Enter to re-point.")
    if st.sidebar.button("Clear cache & reload"):
        st.cache_data.clear()
        st.rerun()

    orch = load_orch_log(workspace / ".orchestrator-log.md")
    trace = load_trace(workspace / "llm_trace.jsonl")

    st.title("Gaussian Squeeze — Episode Visualization")
    st.caption(f"Reading from `{workspace}`")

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
