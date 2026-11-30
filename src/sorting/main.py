"""
End-to-end Vision-Guided Multi-Colour Block Sorting System
Using a Simulated 7-DOF Fetch Robotic Manipulator.

Supports user-defined sorting instructions such as:
  "Sort 2 red blocks and 3 blue blocks"

Pipeline:
  1. Parse requested colours and quantities.
  2. Park arm -> capture aligned RGB-D frame from overhead virtual camera.
  3. Detect visible blocks via OpenCV HSV + depth -> 3D world coordinates.
  4. Check availability; sort only requested quantities into matching bins.
  5. When a requested colour is unavailable, trigger simulated conveyor
     replenishment (discrete spawning, not animated belt motion), re-scan via
     the overhead RGB-D camera, and continue sorting.
  6. Save annotated camera detections, demonstration GIF with HUD overlay,
     and print a clear completion & evaluation summary.

Usage:
    venv312\\Scripts\\python.exe -m src.sorting.main --task "Sort 2 red blocks and 3 blue blocks"
    venv312\\Scripts\\python.exe -m src.sorting.main --human
"""

import os
import sys
import time
import argparse
import cv2
import imageio
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.sorting.scene import (
    FetchSortingEnv,
    ARM_HOME_POS,
    BLOCK_COLOURS,
    MAX_BLOCKS_PER_COLOUR,
)
from src.sorting.camera import OverheadRGBDCamera
from src.sorting.vision import BlockVisionDetector
from src.sorting.controller import CartesianController, is_reachable
from src.sorting.planner import PickPlacePlanner
from src.sorting.inventory import InventoryManager
from src.sorting.task_parser import parse_sorting_request


def _overlay_hud(
    frame_rgb: np.ndarray,
    task_str: str,
    status_line: str,
    completed: dict[str, int],
    requested: dict[str, int],
) -> np.ndarray:
    """Draw a compact status HUD onto the top of a simulation frame."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 52), (20, 20, 26), -1)
    cv2.putText(bgr, f"Task: {task_str}", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 240), 1, cv2.LINE_AA)
    prog = " | ".join(f"{c}:{completed.get(c, 0)}/{q}" for c, q in requested.items())
    cv2.putText(bgr, f"Progress: {prog}", (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 230, 140), 1, cv2.LINE_AA)
    cv2.putText(bgr, status_line, (8, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 210, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_task_sorting(
    instruction: str = "Sort 2 red blocks and 3 blue blocks",
    human_render: bool = False,
    seed: int = 42,
    progress_callback=None,
) -> dict:
    requested = parse_sorting_request(instruction)

    def _emit(status: str, message: str, **extra):
        if progress_callback is not None:
            payload = {
                "status": status,
                "message": message,
                "requested": dict(requested),
                "completed": dict(completed),
                "unavailable": dict(unavailable),
                "replenish_events": inventory.replenish_count,
                "total_sorted": sum(completed.values()),
            }
            payload.update(extra)
            progress_callback(payload)

    print("\n" + "=" * 68)
    print("  Vision-Guided Multi-Colour Block Sorting (7-DOF Fetch Arm)")
    print("=" * 68)
    print(f"  Instruction : {instruction}")
    print(f"  Parsed Plan : {requested}")

    render_mode = "human" if human_render else "rgb_array"
    env = FetchSortingEnv(render_mode=render_mode, width=480, height=480)
    env.reset(seed=seed)

    cam = OverheadRGBDCamera(env.model, env.data, width=480, height=480)
    detector = BlockVisionDetector()
    ctrl = CartesianController(k=10.0, tol=0.015, max_steps=120)
    planner = PickPlacePlanner(controller=ctrl)
    inventory = InventoryManager(rng_seed=seed)

    completed: dict[str, int] = {c: 0 for c in requested}
    unavailable: dict[str, int] = {c: 0 for c in requested}
    vision_latencies_ms: list[float] = []
    loc_errors_mm: list[float] = []
    place_errors_cm: list[float] = []

    raw_frames: list[np.ndarray] | None = [] if not human_render else None
    hud_frames: list[np.ndarray] = []
    record_frames = not human_render
    run_id = f"run_{int(time.time() * 1000)}"
    run_dir = os.path.join(ROOT, "results", "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)

    def _flush_hud(status_line: str):
        if raw_frames:
            for f in raw_frames:
                hud_frames.append(_overlay_hud(f, instruction, status_line, completed, requested))
            raw_frames.clear()

    # ── Initial scan ─────────────────────────────────────────────────────────
    _emit("Initializing", "Resetting MuJoCo FetchSortingEnv and parking arm...")
    print("\n[1] Parking arm and capturing initial overhead RGB-D frame...")
    ctrl.move_to(env, ARM_HOME_POS, gripper_cmd=1.0, render=record_frames, frames=raw_frames)
    _flush_hud("Scanning conveyor via overhead RGB-D...")

    _emit("Detecting objects", "Capturing overhead RGB-D frame and running OpenCV HSV detector...")
    rgb, depth = cam.capture()
    t0 = time.perf_counter()
    detections = detector.detect(rgb, depth, cam, restrict_to_sorting_zone=True)
    vis_ms = (time.perf_counter() - t0) * 1000.0
    vision_latencies_ms.append(vis_ms)

    ann = detector.annotate(rgb, detections)
    ann_path = os.path.join(run_dir, "sorting_initial_detections.png")
    cv2.imwrite(ann_path, cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))

    # Evaluation-only ground truth comparison
    gt_initial = env.get_block_positions()
    initial_det_records = []
    print(f"    Detected {len(detections)} blocks in {vis_ms:.2f} ms:")
    for d in detections:
        err_mm = float(np.linalg.norm(d.center_world_xyz - gt_initial[d.colour])) * 1000.0
        loc_errors_mm.append(err_mm)
        initial_det_records.append({
            "colour": d.colour,
            "pixel_uv": d.pixel_uv,
            "depth_m": round(d.depth_m, 4),
            "xyz": [round(float(v), 4) for v in d.center_world_xyz],
            "loc_err_mm": round(err_mm, 2),
        })
        print(f"      - {d.colour:6s} | est={d.center_world_xyz.round(4)} | err={err_mm:.2f} mm")

    _emit(
        "Detecting objects",
        f"Detected {len(detections)} blocks in {vis_ms:.2f} ms.",
        annotated_path=ann_path,
        detections=initial_det_records,
        vision_ms=round(vis_ms, 2),
    )

    # ── Execute requested sorting plan ───────────────────────────────────────
    print("\n[2] Executing task-based sorting plan...")
    for colour, target_qty in requested.items():
        while completed[colour] < target_qty:
            # Find matching colour on conveyor from current vision detections
            matches = [d for d in detections if d.colour == colour]

            if not matches:
                # Requested colour unavailable on conveyor -> try replenishment
                if not env.can_replenish(colour):
                    remaining = target_qty - completed[colour]
                    unavailable[colour] = remaining
                    print(f"    [UNAVAILABLE] No more '{colour}' blocks in conveyor reserve ({remaining} unfulfilled).")
                    break

                print(f"    [REPLENISH] '{colour}' unavailable on conveyor -> spawning new '{colour}' block...")
                _emit("Replenishing", f"Spawning reserve '{colour}' block onto conveyor...")
                occupied = [d.center_world_xyz for d in detections]
                spawned = inventory.replenish_colour(env, colour, occupied_xy=occupied)
                if spawned is None:
                    unavailable[colour] = target_qty - completed[colour]
                    break

                # Re-scan via overhead RGB-D camera (never pass spawned coords to planner)
                if human_render:
                    env.render()
                ctrl.move_to(env, ARM_HOME_POS, gripper_cmd=1.0, render=record_frames, frames=raw_frames)
                _flush_hud(f"Replenished {colour} -> re-scanning...")
                rgb, depth = cam.capture()
                t0 = time.perf_counter()
                detections = detector.detect(rgb, depth, cam, restrict_to_sorting_zone=True)
                vision_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                matches = [d for d in detections if d.colour == colour]
                if not matches:
                    unavailable[colour] = target_qty - completed[colour]
                    print(f"    [WARNING] Vision did not detect replenished '{colour}' block.")
                    break
                # Evaluation-only ground truth comparison for replenished block
                all_gt_rep = env.get_all_block_positions()[colour]
                rep_loc_err_mm = min(
                    float(np.linalg.norm(matches[0].center_world_xyz - p)) * 1000.0 for p in all_gt_rep
                )
                loc_errors_mm.append(rep_loc_err_mm)

            target_block = matches[0]
            slot_idx = completed[colour]
            if slot_idx >= MAX_BLOCKS_PER_COLOUR:
                remaining = target_qty - completed[colour]
                unavailable[colour] = remaining
                print(f"    [TRAY FULL] '{colour}' tray has all {MAX_BLOCKS_PER_COLOUR} compartments occupied.")
                break
            place_xyz = env.get_bin_slot_position(colour, slot_idx)

            if not is_reachable(target_block.center_world_xyz) or not is_reachable(place_xyz):
                print(f"    [SKIP] Target {target_block.center_world_xyz.round(3)} outside reachable workspace.")
                unavailable[colour] += 1
                detections.remove(target_block)
                continue

            print(
                f"    -> Sorting {colour.upper()} ({completed[colour] + 1}/{target_qty}) "
                f"from {target_block.center_world_xyz.round(3)} -> bin slot {place_xyz.round(3)}"
            )
            _emit("Sorting", f"Picking {colour} ({completed[colour] + 1}/{target_qty}) -> {colour} box...")
            prev_in_box = len(env.get_blocks_in_box(colour))
            res = planner.pick_and_place(
                env,
                pick_xyz=target_block.center_world_xyz,
                place_xyz=place_xyz,
                render=record_frames,
                frames=raw_frames,
            )
            _flush_hud(f"Sorting {colour.upper()} ({completed[colour] + 1}/{target_qty})")

            if res.get("completed"):
                # Post-placement physical verification (evaluation ONLY)
                new_in_box = len(env.get_blocks_in_box(colour))
                placed_ok, closest_dist_cm = env.verify_block_in_compartment(colour, slot_idx)
                if new_in_box > prev_in_box and placed_ok:
                    completed[colour] += 1
                    inventory.record_sorted(colour)
                    place_errors_cm.append(closest_dist_cm)
                    print(f"       [OK] Verified in {colour} box slot {slot_idx} (XY error: {closest_dist_cm:.1f} cm)")
                    _emit("Sorting", f"Placed {colour} ({completed[colour]}/{target_qty}) — slot {slot_idx} verified")
                elif new_in_box > prev_in_box:
                    # Block physically entered the box; count it so we never exceed requested quantity
                    completed[colour] += 1
                    inventory.record_sorted(colour)
                    place_errors_cm.append(closest_dist_cm)
                    print(f"       [OK] Settled in {colour} box (XY offset: {closest_dist_cm:.1f} cm)")
                    _emit("Sorting", f"Placed {colour} ({completed[colour]}/{target_qty})")
                else:
                    print(f"       [MISS] Block did not enter {colour} box (err: {closest_dist_cm:.1f} cm)")
                    _emit("Sorting", f"Placement miss for {colour} slot {slot_idx}")

            # Remove picked block from current detection list and re-scan if more needed
            detections.remove(target_block)

        unavailable[colour] = max(0, target_qty - completed[colour])

    # Park arm cleanly at end
    ctrl.move_to(env, ARM_HOME_POS, gripper_cmd=1.0, render=record_frames, frames=raw_frames)
    _flush_hud("Task complete!")

    # Capture final overhead bin view
    rgb_final, _ = cam.capture()
    final_img_path = os.path.join(run_dir, "sorting_final_state.png")
    cv2.imwrite(final_img_path, cv2.cvtColor(rgb_final, cv2.COLOR_RGB2BGR))

    # Save demonstration GIF (run-scoped so stale GIFs are never shown)
    gif_path = os.path.join(run_dir, "sorting_demo.gif")
    if hud_frames:
        sub_frames = hud_frames[::2]
        imageio.mimwrite(gif_path, sub_frames, fps=15)
        print(f"\n[video] Saved {len(sub_frames)} frames -> {gif_path}")

    mean_vis_ms = float(np.mean(vision_latencies_ms)) if vision_latencies_ms else None
    mean_loc_mm = float(np.mean(loc_errors_mm)) if loc_errors_mm else None
    mean_place_cm = float(np.mean(place_errors_cm)) if place_errors_cm else None
    inv_summary = inventory.summary()

    loc_str = f"{mean_loc_mm:.2f} mm (n={len(loc_errors_mm)})" if mean_loc_mm is not None else "N/A (n=0)"
    vis_str = f"{mean_vis_ms:.2f} ms (n={len(vision_latencies_ms)})" if mean_vis_ms is not None else "N/A (n=0)"
    place_str = f"{mean_place_cm:.2f} cm (n={len(place_errors_cm)})" if mean_place_cm is not None else "N/A (n=0)"

    print("\n" + "-" * 68)
    print("  Final Task Summary")
    print("-" * 68)
    print(f"  Requested   : {requested}")
    print(f"  Completed   : {completed}")
    print(f"  Unavailable : {unavailable}")
    print(f"  Mean 3D vision error : {loc_str} | Mean vision time: {vis_str}")
    print(f"  Mean bin placement   : {place_str}")
    print(f"  Inventory            : {inv_summary}")
    print("=" * 68)

    cam.close()
    env.close()

    all_ok = all(completed[c] == requested[c] for c in requested)
    if all_ok:
        final_status = "Completed"
    elif sum(completed.values()) > 0:
        final_status = "Partially Completed"
    else:
        final_status = "Failed"
    result_dict = {
        "run_id": run_id,
        "status": final_status,
        "all_completed": all_ok,
        "requested": requested,
        "completed": completed,
        "unavailable": unavailable,
        "mean_loc_error_mm": round(mean_loc_mm, 2) if mean_loc_mm is not None else None,
        "loc_sample_count": len(loc_errors_mm),
        "mean_vision_ms": round(mean_vis_ms, 2) if mean_vis_ms is not None else None,
        "vision_sample_count": len(vision_latencies_ms),
        "mean_place_cm": round(mean_place_cm, 2) if mean_place_cm is not None else None,
        "place_sample_count": len(place_errors_cm),
        "inventory": inv_summary,
        "initial_detections": initial_det_records,
        "initial_detections_path": ann_path,
        "final_state_path": final_img_path,
        "gif_path": gif_path if hud_frames else None,
    }
    _emit(final_status, "Sorting task finished.", result=result_dict)
    return result_dict


def main():
    parser = argparse.ArgumentParser(description="Vision-Guided Multi-Colour Block Sorting")
    parser.add_argument(
        "--task",
        type=str,
        default="Sort 2 red blocks and 3 blue blocks",
        help="User sorting instruction, e.g. 'Sort 2 red blocks and 3 blue blocks'",
    )
    parser.add_argument("--human", action="store_true", help="Open live MuJoCo viewer window")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = run_task_sorting(instruction=args.task, human_render=args.human, seed=args.seed)
    all_ok = all(res["completed"][c] == res["requested"][c] for c in res["requested"])
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
