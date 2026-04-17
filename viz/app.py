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


_CELL_VISUAL = {
    0: ("  ", "#1a1a2e"),    # EMPTY - dark floor
    1: ("", "#4a4a5a"),       # WALL - grey
    2: ("🎯", "#2d5a27"),    # GOAL - green
    3: ("🍲", "#8b4513"),    # POT - brown
    4: ("🍽", "#6a5acd"),    # PLATE_PILE - purple
    5: ("🧅", "#daa520"),    # INGREDIENT_PILE - gold
}

_AGENT_EMOJI = {0: "🧑", 1: "👩", 2: "🧔", 3: "👧"}
_HOLD_EMOJI = {"ingredient_0": "🧅", "plate": "🍽", "dish": "🍛", "": ""}
_DIR_SYMBOL = {"→": "→", "←": "←", "↑": "↑", "↓": "↓"}


def _render_oc_grid_html(frame: dict) -> str:
    """Render the kitchen as an HTML table with colored cells and emoji."""
    grid = frame.get("grid", [])
    width = frame.get("width", 0)
    height = frame.get("height", 0)
    if not grid or not width:
        return ""

    agent_map = {(a["x"], a["y"]): a for a in frame.get("agents", [])}
    pot_map = {(p["x"], p["y"]): p for p in frame.get("pots", [])}

    cell_size = 56
    html = f'<table style="border-collapse:collapse;margin:auto;font-size:20px;">\n'
    for y in range(height):
        html += "<tr>"
        for x in range(width):
            cell_type = grid[y][x] if y < len(grid) and x < len(grid[y]) else 1
            emoji, bg = _CELL_VISUAL.get(cell_type, ("?", "#333"))
            content = emoji
            title = ""

            # Agent overlay
            if (x, y) in agent_map:
                a = agent_map[(x, y)]
                ae = _AGENT_EMOJI.get(a["id"], "👤")
                d = a.get("dir", "")
                hold = a.get("holding", "")
                he = _HOLD_EMOJI.get(hold, "")
                content = f"{ae}{d}" + (f"<br><span style='font-size:14px'>{he}</span>" if he else "")
                title = f'Agent {a["id"]}: holding={hold or "empty"}'
                bg = "#2a4a7f" if a["id"] == 0 else "#7f2a4a"

            # Pot state overlay
            if (x, y) in pot_map:
                p = pot_map[(x, y)]
                if p.get("cooked"):
                    content = "🍲✅"
                    title = "Pot: READY"
                elif p.get("cooking_timer", -1) > 0:
                    content = f"🍲{p['cooking_timer']}"
                    title = f"Pot: cooking {p['cooking_timer']}"
                elif p.get("ingredients", 0) > 0:
                    content = f"🍲{p['ingredients']}"
                    title = f"Pot: {p['ingredients']}/3"
                else:
                    content = "🍲"
                    title = "Pot: empty"

            html += (
                f'<td style="width:{cell_size}px;height:{cell_size}px;'
                f'background:{bg};text-align:center;border:1px solid #555;'
                f'color:white;font-size:18px;" title="{title}">{content}</td>'
            )
        html += "</tr>\n"
    html += "</table>"
    return html


def _render_oc_status(frame: dict) -> str:
    """Text status below the grid. Each item on its own line (markdown)."""
    step = frame.get("step", "?")
    max_steps = frame.get("max_steps", "?")
    score = frame.get("score", 0)

    lines = [
        f"### 🏆 Score: {score}  ⏱ Step {step}",
        "",
    ]

    # Legend
    lines.append("**Legend:** 🧅 ingredient pile · 🍲 pot · 🍽 plate pile · 🎯 serving goal")
    lines.append("")

    # Agents
    lines.append("**Agents:**")
    for a in frame.get("agents", []):
        hold = a.get("holding") or "empty"
        d = a.get("dir", "?")
        ae = _AGENT_EMOJI.get(a["id"], "👤")
        hold_icon = _HOLD_EMOJI.get(hold, "")
        lines.append(f"- {ae} **Agent {a['id']}** ({a['x']},{a['y']}){d}  holding: **{hold}** {hold_icon}")

    lines.append("")

    # Pots
    lines.append("**Pots:**")
    for i, p in enumerate(frame.get("pots", [])):
        if p.get("cooked"):
            lines.append(f"- 🍲 Pot {i}: **✅ READY** — pick up with plate!")
        elif p.get("cooking_timer", -1) > 0:
            lines.append(f"- 🍲 Pot {i}: cooking (**{p['cooking_timer']}** steps left)")
        elif p.get("ingredients", 0) > 0:
            lines.append(f"- 🍲 Pot {i}: **{p['ingredients']}/3** ingredients")
        else:
            lines.append(f"- 🍲 Pot {i}: empty")

    event = frame.get("event", "")
    if event:
        lines.append("")
        lines.append(f"⚡ **Event: {event}**")

    return "\n".join(lines)


def section_overcooked_replay(game_log: pd.DataFrame, trace: pd.DataFrame = None):
    st.subheader("🍳 Kitchen")

    # ── Top bar: Run experiment + Load history ──
    run_col, hist_col = st.columns([1, 2])
    with run_col:
        run_clicked = st.button("🚀 Run Experiment", type="primary")
    with hist_col:
        workspace = Path(st.session_state.get("_workspace", "workspace/overcooked"))
        workspace_root = workspace.parent
        history_dirs = sorted(
            [d.parent for d in workspace_root.glob("*/game_log.jsonl")],
            reverse=True,
        )
        if history_dirs:
            options = [str(d) for d in history_dirs]
            current = str(workspace)
            idx = options.index(current) if current in options else 0
            sel = st.selectbox("Load trajectory", options, index=idx, key="oc_hist")
            if sel != str(workspace):
                st.session_state["_workspace"] = sel
                st.cache_data.clear()
                st.rerun()

    # ── Run experiment with real-time display ──
    if run_clicked:
        _run_experiment_realtime(trace)
        st.cache_data.clear()
        st.rerun()

    if game_log.empty:
        st.info("No data yet. Click **Run Experiment** or select a history trajectory.")
        return

    # ── Playback controls + slider (always visible) ──
    max_frame = len(game_log) - 1

    if "_oc_playing" not in st.session_state:
        st.session_state["_oc_playing"] = False

    ctrl_cols = st.columns([1, 1, 1, 1, 3])
    with ctrl_cols[0]:
        if st.button("▶" if not st.session_state["_oc_playing"] else "⏸"):
            st.session_state["_oc_playing"] = not st.session_state["_oc_playing"]
            st.rerun()
    with ctrl_cols[1]:
        speed = st.selectbox("Speed", [0.5, 1.0, 2.0, 4.0], index=1, key="oc_speed")
    with ctrl_cols[2]:
        if st.button("⏮"):
            st.session_state["_oc_playing"] = False
            st.session_state["_oc_pos"] = 0
            st.rerun()
    with ctrl_cols[3]:
        st.caption(f"{max_frame + 1} frames")

    # Auto-advance: bump slider value BEFORE rendering it
    if st.session_state["_oc_playing"]:
        cur = st.session_state.get("oc_slider", 0)
        if cur < max_frame:
            st.session_state["oc_slider"] = cur + 1
        else:
            st.session_state["_oc_playing"] = False

    # Slider always visible
    if max_frame == 0:
        frame_idx = 0
        st.caption("Only 1 frame available.")
    else:
        frame_idx = st.slider("Frame", 0, max_frame, 0, key="oc_slider")

    frame = game_log.iloc[frame_idx].to_dict()
    _render_frame_block(frame, trace, game_log, frame_idx)

    # Schedule next advance
    if st.session_state["_oc_playing"] and frame_idx < max_frame:
        import time as _time
        _time.sleep(max(0.1, 1.0 / speed))
        st.rerun()


def _render_frame_block(frame: dict, trace, game_log, frame_idx: int):
    """Render: left=status, center=grid+chart, right=orch(top)+workers(bottom)."""
    left, center, right = st.columns([1.5, 3, 2.5])

    # ── Left: Status panel ──
    with left:
        score = frame.get("score", 0)
        step = frame.get("step", "?")
        st.markdown(f"### 🏆 {score}")
        st.markdown(f"**⏱ Step {step}**")
        st.markdown("---")
        for a in frame.get("agents", []):
            hold = a.get("holding") or "empty"
            ae = _AGENT_EMOJI.get(a["id"], "👤")
            he = _HOLD_EMOJI.get(hold, "")
            st.markdown(
                f"{ae} **Agent {a['id']}**  \n"
                f"({a['x']},{a['y']}){a.get('dir','')}  \n"
                f"{he} {hold}"
            )
        st.markdown("---")
        for i, p in enumerate(frame.get("pots", [])):
            if p.get("cooked"):
                st.markdown(f"🍲 Pot {i}: **✅ READY**")
            elif p.get("cooking_timer", -1) > 0:
                pct = max(0.0, 1.0 - p["cooking_timer"] / 20.0)
                st.markdown(f"🍲 Pot {i}: cooking")
                st.progress(pct)
            elif p.get("ingredients", 0) > 0:
                st.markdown(f"🍲 Pot {i}: **{p['ingredients']}/3** 🧅")
            else:
                st.markdown(f"🍲 Pot {i}: empty")
        event = frame.get("event", "")
        if event:
            st.warning(f"⚡ {event}")

    # ── Center: Kitchen grid + score chart ──
    with center:
        # Prefer rendered image from original overcooked_ai visualizer
        frame_img = frame.get("frame_image")
        workspace_path = Path(st.session_state.get("_workspace", "workspace/overcooked"))
        if frame_img and (workspace_path / str(frame_img)).exists():
            st.image(str(workspace_path / str(frame_img)), use_container_width=True)
        else:
            grid_html = _render_oc_grid_html(frame)
            if grid_html:
                st.markdown(grid_html, unsafe_allow_html=True)
            else:
                st.caption("(no grid data)")
        st.caption("🧅 onion · 🍲 pot · 🍽 plates · 🎯 goal")
        if game_log is not None and "score" in game_log.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(game_log))), y=game_log["score"],
                mode="lines", name="score", line=dict(width=2, color="#4CAF50"),
            ))
            fig.add_trace(go.Scatter(
                x=[frame_idx], y=[frame.get("score", 0)],
                mode="markers", showlegend=False,
                marker=dict(size=12, color="red", symbol="circle"),
            ))
            events_df = game_log[game_log["event"].astype(str).str.len() > 0]
            if not events_df.empty:
                fig.add_trace(go.Scatter(
                    x=events_df.index.tolist(), y=events_df["score"],
                    mode="markers", name="events",
                    marker=dict(size=8, symbol="star", color="orange"),
                    text=events_df["event"], hovertemplate="%{text}",
                ))
            fig.update_layout(
                xaxis_title="frame", yaxis_title="score",
                height=140, margin=dict(l=30, r=10, t=5, b=25),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Right: Orchestrator (top) + Worker actions (bottom) ──
    with right:
        st.markdown("**📋 Orchestrator**")
        if trace is not None and not trace.empty:
            _inline_orch_plan(trace, frame.get("step", 0))
        else:
            st.caption("No plan yet.")
        st.markdown("---")
        st.markdown("**🔧 Workers**")
        if trace is not None and not trace.empty:
            _inline_worker_actions(trace, frame.get("step", 0))
        else:
            st.caption("No actions yet.")


def _run_experiment_realtime(trace):
    """Run Overcooked smoke and show real-time kitchen updates."""
    import subprocess
    import time as _time

    workspace = Path(st.session_state.get("_workspace", "workspace/overcooked"))
    game_log_path = workspace / "game_log.jsonl"

    if workspace.exists():
        import shutil
        shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True, exist_ok=True)

    st.info("🔬 Starting experiment...")
    progress = st.progress(0)
    frame_ph = st.empty()

    proc = subprocess.Popen(
        ["uv", "run", "--group", "overcooked", "python", "scripts/oc_smoke.py"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=str(Path.cwd()),
    )

    last_count = 0
    max_steps = 100

    while proc.poll() is None:
        _time.sleep(0.8)
        if game_log_path.exists():
            try:
                lines = game_log_path.read_text(encoding="utf-8").strip().splitlines()
                if lines and len(lines) > last_count:
                    last_count = len(lines)
                    frame = json.loads(lines[-1])
                    progress.progress(min(1.0, frame.get("step", 0) / max_steps))
                    with frame_ph.container():
                        gcol, pcol = st.columns([3, 2])
                        with gcol:
                            html = _render_oc_grid_html(frame)
                            if html:
                                st.markdown(html, unsafe_allow_html=True)
                            st.markdown(_render_oc_status(frame))
                        with pcol:
                            st.metric("Frames", last_count)
                            st.metric("Step", frame.get("step", "?"))
                            if frame.get("event"):
                                st.warning(frame["event"])
            except (json.JSONDecodeError, IndexError):
                pass

    progress.progress(1.0)
    stdout, stderr = proc.communicate()
    if proc.returncode == 0:
        st.success(f"Experiment complete! {last_count} frames.")
    else:
        st.error(f"Failed (exit {proc.returncode})")
        if stderr:
            st.code(stderr.decode("utf-8", errors="replace")[:500])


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


def _inline_orch_plan(trace: pd.DataFrame, current_step: int):
    """Show the orchestrator plan that's active at the current game step."""
    st.markdown("**Orchestrator Plan**")
    if trace.empty:
        st.caption("No plan data yet.")
        return
    orch_calls = trace[trace["tag"] == "orchestrator"].reset_index(drop=True)
    if orch_calls.empty:
        st.caption("No orchestrator calls.")
        return

    # Find the latest plan that was issued before current_step
    # We infer plan step from the input state text (look for "step N/M")
    import re as _re
    best_idx = 0
    for i, row in orch_calls.iterrows():
        msgs = row.get("messages", [])
        for m in msgs:
            if m.get("role") == "user":
                match = _re.search(r"step (\d+)/", m.get("content", ""))
                if match and int(match.group(1)) <= current_step:
                    best_idx = i

    row = orch_calls.iloc[best_idx]
    resp = row.get("response", "")
    parsed = _try_extract_json(resp)

    if parsed and "assignments" in parsed:
        for a in parsed["assignments"]:
            emoji = _AGENT_EMOJI.get(a.get("agent_id", 0), "👤")
            st.markdown(f"{emoji} **{a.get('role', '?')}**")
            st.caption(a.get("detail", ""))
        if parsed.get("reasoning"):
            st.info(f"💭 {parsed['reasoning']}")
    else:
        st.code(resp[:200], language=None)

    st.caption(f"Plan #{best_idx + 1} of {len(orch_calls)}")


def _inline_worker_actions(trace: pd.DataFrame, current_step: int):
    """Show the most recent worker actions near the current game step."""
    worker_calls = trace[trace["tag"].str.startswith("worker_", na=False)].reset_index(drop=True)
    if worker_calls.empty:
        st.caption("No worker actions yet.")
        return

    # Show latest 2-3 actions per agent
    for tag in sorted(worker_calls["tag"].unique()):
        agent_calls = worker_calls[worker_calls["tag"] == tag].tail(3)
        ae = _AGENT_EMOJI.get(int(tag.split("_")[-1]), "👤")
        for _, row in agent_calls.iterrows():
            resp = row.get("response", "")
            parsed = _try_extract_json(resp)
            if not parsed:
                continue
            thought = (parsed.get("thought") or "")[:60]
            if "action" in parsed and parsed["action"]:
                tool = parsed["action"].get("tool", "?")
                args = parsed["action"].get("args", {})
                cmd = args.get("cmd", "")
                if cmd:
                    st.markdown(f"{ae} `{tool}` → **{cmd}**")
                else:
                    st.markdown(f"{ae} `{tool}`")
            elif "final" in parsed:
                st.markdown(f"{ae} ✅ final: {parsed['final']}")
            if thought:
                st.caption(f"💭 {thought}...")


def _sidebar_orch_plan(trace: pd.DataFrame):
    """Show orchestrator's latest role assignments in the sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Orchestrator Plan")
    if trace.empty:
        st.sidebar.caption("No trace data yet.")
        return
    orch_calls = trace[trace["tag"] == "orchestrator"].reset_index(drop=True)
    if orch_calls.empty:
        st.sidebar.caption("No orchestrator calls yet.")
        return

    # Show each replan as an expander
    for i, row in orch_calls.iterrows():
        resp = row.get("response", "")
        parsed = _try_extract_json(resp)
        label = f"Plan #{i+1}"
        if parsed and "assignments" in parsed:
            roles = ", ".join(a.get("role", "?") for a in parsed["assignments"])
            label = f"Plan #{i+1}: {roles}"
        with st.sidebar.expander(label, expanded=(i == len(orch_calls) - 1)):
            if parsed and "assignments" in parsed:
                for a in parsed["assignments"]:
                    emoji = _AGENT_EMOJI.get(a.get("agent_id", 0), "👤")
                    st.markdown(f"{emoji} **{a.get('role', '?')}**: {a.get('detail', '')}")
                if parsed.get("reasoning"):
                    st.caption(f"💭 {parsed['reasoning']}")
            else:
                st.code(resp[:300], language=None)


def _detect_scenario(workspace: Path) -> str:
    """Auto-detect whether workspace is GS or Overcooked."""
    if (workspace / "game_log.jsonl").exists():
        return "overcooked"
    # Check path name hint
    ws_name = workspace.name.lower()
    if "overcooked" in ws_name or "oc" in ws_name:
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
    live_mode = st.sidebar.toggle("Live mode (auto-refresh)", value=False)
    refresh_interval = st.sidebar.slider("Refresh interval (s)", 1, 10, 3) if live_mode else 3
    if st.sidebar.button("Clear cache & reload"):
        st.cache_data.clear()
        st.rerun()

    st.session_state["_live_mode"] = live_mode
    scenario = _detect_scenario(workspace)
    trace = load_trace(workspace / "llm_trace.jsonl")

    if scenario == "overcooked":
        st.title("Overcooked — Episode Visualization")
        st.caption(f"Reading from `{workspace}`")

        game_log = load_game_log(workspace / "game_log.jsonl")

        # Sidebar: orchestrator plan summary
        _sidebar_orch_plan(trace)

        section_overcooked_replay(game_log, trace)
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


    # Live mode: auto-refresh by clearing cache and re-running after interval
    if live_mode:
        import time as _time
        _time.sleep(refresh_interval)
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()
