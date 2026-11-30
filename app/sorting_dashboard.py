"""
VisionArm — Streamlit Demonstration Dashboard
Project: Vision-Guided Multi-Colour Block Sorting Using a Simulated 7-DOF Robotic Manipulator

Launch from repository root:
    .\\venv312\\Scripts\\python.exe -m streamlit run app/sorting_dashboard.py
"""

import os
import sys
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.sorting.scene import BLOCK_COLOURS, MAX_BLOCKS_PER_COLOUR
from src.sorting.task_parser import parse_sorting_request
from src.sorting.main import run_task_sorting


# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionArm | Autonomous Block Sorting",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom Dark Navy / Cyan Styling ──────────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1e293b;
    }
    .va-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 1.25rem;
        background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    .va-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .va-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0.15rem 0 0 0;
    }
    .va-badge {
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid;
    }
    .va-card {
        background-color: #111827;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .va-metric-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .va-metric-val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .va-metric-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


STATUS_STYLES = {
    "Idle":                ("#94a3b8", "#1e293b", "#334155"),
    "Initializing":        ("#38bdf8", "#0c4a6e", "#0284c7"),
    "Detecting objects":   ("#38bdf8", "#0c4a6e", "#0284c7"),
    "Sorting":             ("#60a5fa", "#1e3a8a", "#2563eb"),
    "Replenishing":        ("#fbbf24", "#451a03", "#d97706"),
    "Completed":           ("#34d399", "#064e3b", "#10b981"),
    "Partially Completed": ("#fbbf24", "#451a03", "#d97706"),
    "Failed":              ("#f87171", "#450a0a", "#ef4444"),
}


def _init_state():
    defaults = {
        "running": False,
        "status": "Idle",
        "status_msg": "Ready to start sorting task.",
        "instruction": "Sort 2 red blocks and 3 blue blocks",
        "last_result": None,
        "last_error": None,
        "progress_state": None,
        "annotated_path": None,
        "detections": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_header(status: str):
    fg, bg, border = STATUS_STYLES.get(status, STATUS_STYLES["Idle"])
    st.markdown(
        f"""
        <div class="va-header">
            <div>
                <div class="va-title">VisionArm</div>
                <div class="va-subtitle">Vision-Guided Autonomous Block Sorting &middot; 7-DOF Fetch Manipulator (MuJoCo)</div>
            </div>
            <div class="va-badge" style="color:{fg}; background-color:{bg}; border-color:{border};">
                Status: {status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="va-card">
            <div class="va-metric-label">{label}</div>
            <div class="va-metric-val">{value}</div>
            <div class="va-metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_progress_block(container, prog: dict | None):
    with container:
        if not prog:
            st.info("No active or completed sorting run yet. Configure a task and click **Start Sorting**.")
            return

        requested = prog.get("requested", {})
        completed = prog.get("completed", {})
        unavailable = prog.get("unavailable", {})
        replenish_events = prog.get("replenish_events", 0)
        total_sorted = prog.get("total_sorted", sum(completed.values()))

        c1, c2 = st.columns(2)
        c1.metric("Total Blocks Sorted", total_sorted)
        c2.metric("Replenishment Events", replenish_events)

        for colour in BLOCK_COLOURS:
            req = requested.get(colour, 0)
            comp = completed.get(colour, 0)
            unavail = unavailable.get(colour, 0)
            rem = max(0, req - comp - unavail)
            ratio = (comp / req) if req > 0 else 0.0
            extra = f" | Unavail: {unavail}" if unavail > 0 else (f" | Remaining: {rem}" if rem > 0 else "")
            st.markdown(f"**{colour.capitalize()}**: `{comp}/{req}`{extra}")
            st.progress(min(1.0, ratio))


def main():
    _init_state()

    header_slot = st.empty()
    with header_slot.container():
        _render_header(st.session_state.status)

    # ── Sidebar: Task Configuration ──────────────────────────────────────────
    with st.sidebar:
        st.subheader("Task Configuration")

        mode = st.radio(
            "Demonstration Mode",
            [
                "Mode A: Streamlit Dashboard (Headless + Replay)",
                "Mode B: Interactive MuJoCo Viewer (--human)",
            ],
            index=0,
            disabled=st.session_state.running,
        )
        human_mode = mode.startswith("Mode B")
        if human_mode:
            st.info(
                "Mode B launches the native MuJoCo GLFW viewer as a separate desktop window. "
                "Streamlit displays live task progress and final metrics."
            )

        st.markdown("---")
        instruction_input = st.text_input(
            "Sorting Instruction",
            value=st.session_state.instruction,
            disabled=st.session_state.running,
            help="Examples: 'Sort 2 red blocks and 3 blue blocks', 'green: 1, yellow: 2', 'sort all blocks'",
        )
        st.session_state.instruction = instruction_input

        col_s1, col_s2 = st.columns(2)
        if col_s1.button("Sample Task", use_container_width=True, disabled=st.session_state.running):
            st.session_state.instruction = "Sort 2 red blocks and 3 blue blocks"
            st.rerun()
        if col_s2.button("Sort All (1 each)", use_container_width=True, disabled=st.session_state.running):
            st.session_state.instruction = "sort all blocks"
            st.rerun()

        with st.expander(f"Quick-Select Colour Quantities (max {MAX_BLOCKS_PER_COLOUR}/colour)", expanded=False):
            q_cols = {}
            c_left, c_right = st.columns(2)
            for idx, colour in enumerate(BLOCK_COLOURS):
                target_col = c_left if idx % 2 == 0 else c_right
                q_cols[colour] = target_col.number_input(
                    colour.capitalize(),
                    min_value=0,
                    max_value=MAX_BLOCKS_PER_COLOUR,
                    value=0,
                    step=1,
                    key=f"qty_{colour}",
                    disabled=st.session_state.running,
                )
            if st.button("Apply Quick-Select", use_container_width=True, disabled=st.session_state.running):
                parts = [f"{qty} {c}" for c, qty in q_cols.items() if qty > 0]
                if parts:
                    st.session_state.instruction = "Sort " + " and ".join(parts)
                    st.rerun()
                else:
                    st.warning("Select at least 1 block.")

        # Validate instruction using existing parse_sorting_request()
        parsed_plan = None
        parse_error = None
        try:
            parsed_plan = parse_sorting_request(st.session_state.instruction)
            st.caption(f"Parsed plan: `{parsed_plan}`")
        except ValueError as exc:
            parse_error = str(exc)
            st.error(parse_error)

        start_clicked = st.button(
            "Start Sorting",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state.running or parse_error is not None),
        )

    # ── Main Layout: Visualization & Progress ────────────────────────────────
    vis_col, prog_col = st.columns([1.45, 1.0], gap="large")

    with vis_col:
        st.subheader("Simulation & Overhead RGB-D Vision")
        status_banner = st.empty()
        status_banner.caption(st.session_state.status_msg)
        vis_tabs = st.tabs(["Overhead Detections", "Recorded Simulation Replay", "Final Bin State"])

        with vis_tabs[0]:
            det_img_slot = st.empty()
            det_table_slot = st.empty()
        with vis_tabs[1]:
            replay_slot = st.empty()
        with vis_tabs[2]:
            final_img_slot = st.empty()

    with prog_col:
        st.subheader("Task Progress & Inventory")
        prog_slot = st.empty()
        _render_progress_block(prog_slot, st.session_state.progress_state)

    # ── Execute Backend When Start Clicked ───────────────────────────────────
    if start_clicked and not st.session_state.running and parse_error is None:
        st.session_state.running = True
        st.session_state.last_error = None
        st.session_state.last_result = None
        st.session_state.progress_state = None
        st.session_state.detections = []
        st.session_state.annotated_path = None
        det_img_slot.empty()
        det_table_slot.empty()
        replay_slot.empty()
        final_img_slot.empty()

        def _on_progress(evt: dict):
            st.session_state.status = evt["status"]
            st.session_state.status_msg = evt["message"]
            st.session_state.progress_state = evt
            with header_slot.container():
                _render_header(evt["status"])
            status_banner.info(f"**{evt['status']}:** {evt['message']}")
            _render_progress_block(prog_slot, evt)

            if evt.get("annotated_path") and os.path.exists(evt["annotated_path"]):
                st.session_state.annotated_path = evt["annotated_path"]
                det_img_slot.image(
                    evt["annotated_path"],
                    caption="Overhead RGB-D Camera — HSV + Median Depth Detections",
                    use_container_width=True,
                )
            if evt.get("detections"):
                st.session_state.detections = evt["detections"]
                det_table_slot.dataframe(evt["detections"], use_container_width=True, hide_index=True)

        try:
            res = run_task_sorting(
                instruction=st.session_state.instruction,
                human_render=human_mode,
                seed=42,
                progress_callback=_on_progress,
            )
            st.session_state.last_result = res
            st.session_state.status = res["status"]
            st.session_state.status_msg = (
                "Sorting task completed." if res["all_completed"] else "Task finished with unfulfilled items."
            )
        except Exception as exc:
            st.session_state.status = "Failed"
            st.session_state.status_msg = f"Execution error: {exc}"
            st.session_state.last_error = str(exc)
        finally:
            st.session_state.running = False
            with header_slot.container():
                _render_header(st.session_state.status)

    # ── Populate Visualization Slots from Latest Run ─────────────────────────
    if st.session_state.last_error:
        st.error(f"Simulation failed: {st.session_state.last_error}")

    res = st.session_state.last_result
    ann_path = (res or {}).get("initial_detections_path") or st.session_state.annotated_path
    if ann_path and os.path.exists(ann_path):
        det_img_slot.image(
            ann_path,
            caption="Overhead RGB-D Camera — HSV + Median Depth Detections",
            use_container_width=True,
        )
    else:
        det_img_slot.info("Overhead RGB-D detections will appear here after running a task.")

    dets = (res or {}).get("initial_detections") or st.session_state.detections
    if dets:
        det_table_slot.dataframe(dets, use_container_width=True, hide_index=True)

    gif_path = (res or {}).get("gif_path")
    if gif_path and os.path.exists(gif_path):
        replay_slot.image(
            gif_path,
            caption="Recorded Simulation Replay (Headless Mode — not a live camera feed)",
            use_container_width=True,
        )
    elif human_mode and res is not None:
        replay_slot.info("Mode B ran in the native interactive MuJoCo GLFW window (no headless GIF recorded).")
    else:
        replay_slot.info("Run Mode A (Streamlit Dashboard) to generate and view the recorded simulation replay.")

    final_path = (res or {}).get("final_state_path")
    if final_path and os.path.exists(final_path):
        final_img_slot.image(
            final_path,
            caption="Final Overhead View — Destination Bins & Conveyor",
            use_container_width=True,
        )
    else:
        final_img_slot.info("Final overhead bin state will appear after task completion.")

    # ── Results and Performance Dashboard ────────────────────────────────────
    st.markdown("---")
    st.subheader("Results & Performance Dashboard")

    if res is None:
        st.caption("Complete a sorting run to view localization, vision timing, and placement metrics.")
    else:
        loc_val = f"{res['mean_loc_error_mm']:.2f} mm" if res["mean_loc_error_mm"] is not None else "N/A"
        vis_val = f"{res['mean_vision_ms']:.2f} ms" if res["mean_vision_ms"] is not None else "N/A"
        plc_val = f"{res['mean_place_cm']:.2f} cm" if res["mean_place_cm"] is not None else "N/A"

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _metric_card(
                "Overall Task Status",
                res["status"],
                f"Sorted {res['inventory']['total_sorted']} / {sum(res['requested'].values())} requested",
            )
        with m2:
            _metric_card(
                "Mean 3D Localization Error",
                loc_val,
                f"Samples: n={res['loc_sample_count']} (simulation eval)",
            )
        with m3:
            _metric_card(
                "Mean CV Processing Time",
                vis_val,
                f"Samples: n={res['vision_sample_count']} (Windows laptop CPU)",
            )
        with m4:
            _metric_card(
                "Mean Bin Placement Error",
                plc_val,
                f"Samples: n={res['place_sample_count']} (XY vs assigned slot)",
            )

        with st.expander("Detailed Task Breakdown", expanded=False):
            st.json(
                {
                    "requested": res["requested"],
                    "completed": res["completed"],
                    "unavailable": res["unavailable"],
                    "replenishment_events": res["inventory"]["replenish_events"],
                    "sorted_counts_total": res["inventory"]["sorted_counts"],
                }
            )
        st.caption(
            "Note: Processing times were measured on a Windows laptop CPU and do not represent "
            "Raspberry Pi or NVIDIA Jetson Nano edge-device benchmarks."
        )


if __name__ == "__main__":
    main()
