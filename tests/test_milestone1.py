"""
Milestone 1 — FetchPickAndPlace-v4 on Windows: pick-and-lift demonstration.

Tests (in order):
  1. FetchPickAndPlace-v4 launches and renders.
  2. Arm moves to a specified Cartesian position (gripper open hover).
  3. Gripper opens fully.
  4. Arm descends to block.
  5. Gripper closes on block.
  6. Arm lifts block to hover height.
  7. Verifies block was actually lifted (Z > table surface + threshold).

Usage:
    venv312\Scripts\python.exe tests\test_milestone1.py
"""

import os
import sys
import time
import numpy as np

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# ── Force GLFW on Windows (env_utils also does this, belt-and-suspenders) ──
if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")

# ── Apply pybind11 compatibility patch from existing repo code ───────────────
try:
    from src.rl.env_utils import apply_mujoco_utils_patch, setup_headless_rendering
    setup_headless_rendering()
    apply_mujoco_utils_patch()
    print("[patch] pybind11 compatibility patch applied.")
except Exception as e:
    print(f"[patch] Warning: could not apply compat patch: {e}")

import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

from src.sorting.controller import CartesianController

# ── Constants ────────────────────────────────────────────────────────────────
HOVER_HEIGHT_OFFSET = 0.15   # metres above block to hover before descending
LIFT_HEIGHT         = 0.15   # metres to lift after grasping
GRIPPER_OPEN        = 1.0    # action[3] value to open jaw
GRIPPER_CLOSE       = -1.0   # action[3] value to close jaw
LIFT_SUCCESS_THRESH = 0.04   # block must rise at least 4 cm to count as lifted

RENDER = "--human" in sys.argv   # pass --human for live GLFW window


# ════════════════════════════════════════════════════════════════════════════
def run_milestone():
    print("\n" + "=" * 60)
    print("  MILESTONE 1 — FetchPickAndPlace-v4 Pick-and-Lift Test")
    print("=" * 60)

    # ── 1. Launch environment ────────────────────────────────────────────────
    print("\n[1] Launching FetchPickAndPlace-v4 ...")
    t0 = time.perf_counter()
    render_mode = "human" if RENDER else "rgb_array"
    try:
        env = gym.make("FetchPickAndPlace-v4", render_mode=render_mode)
    except Exception as exc:
        print(f"    FAILED to create environment: {exc}")
        return False
    launch_ms = (time.perf_counter() - t0) * 1000
    print(f"    OK — launched in {launch_ms:.0f} ms")

    obs, info = env.reset(seed=42)
    print(f"    Observation keys : {list(obs.keys())}")
    print(f"    Observation shape: {obs['observation'].shape}")
    print(f"    Action space     : {env.action_space}")

    # ── Probe initial state ──────────────────────────────────────────────────
    raw = env.unwrapped._get_obs()
    ee_pos   = np.asarray(raw["observation"][:3])
    obj_pos  = np.asarray(raw["observation"][3:6])   # object position
    print(f"\n    Initial EE  position : {ee_pos.round(4)}")
    print(f"    Initial block position: {obj_pos.round(4)}")

    # ── 2. Render one frame ─────────────────────────────────────────────────
    print("\n[2] Rendering first frame ...")
    if render_mode == "rgb_array":
        frame = env.render()
        if frame is None or np.mean(frame) < 5.0:
            print("    FAILED — rendered frame is None or black.")
            env.close()
            return False
        print(f"    OK — frame shape {frame.shape}, mean pixel {np.mean(frame):.1f}")
    else:
        env.render()
        print("    OK — human window opened.")

    ctrl = CartesianController(k=10.0, tol=0.015, max_steps=120)
    frames = [] if render_mode == "rgb_array" else None

    # ── 3. Open gripper ─────────────────────────────────────────────────────
    print("\n[3] Opening gripper ...")
    ctrl.set_gripper(env, GRIPPER_OPEN, hold_steps=20,
                     render=(render_mode == "rgb_array"), frames=frames)
    raw = env.unwrapped._get_obs()
    finger_pos = raw["observation"][9:11]   # l_finger, r_finger positions
    print(f"    Finger positions after open: {finger_pos.round(4)}")
    print("    OK")

    # ── 4. Move to hover above block ────────────────────────────────────────
    hover_target = obj_pos.copy()
    hover_target[2] += HOVER_HEIGHT_OFFSET
    print(f"\n[4] Moving to hover above block: {hover_target.round(4)} ...")
    result = ctrl.move_to(env, hover_target, gripper_cmd=GRIPPER_OPEN,
                          render=(render_mode == "rgb_array"), frames=frames)
    print(f"    Steps: {result['steps_taken']}, converged: {result['converged']}, "
          f"dist: {result['final_distance_m']*100:.1f} cm")
    if not result["converged"]:
        print("    WARNING — did not converge to hover position.")

    # ── 5. Descend to block ──────────────────────────────────────────────────
    # Refresh block position after moving (it may shift slightly)
    raw = env.unwrapped._get_obs()
    obj_pos = np.asarray(raw["observation"][3:6])
    grasp_target = obj_pos.copy()
    grasp_target[2] += 0.005   # very slightly above centre so fingers straddle
    print(f"\n[5] Descending to block: {grasp_target.round(4)} ...")
    result = ctrl.move_to(env, grasp_target, gripper_cmd=GRIPPER_OPEN,
                          tol=0.015, max_steps=100,
                          render=(render_mode == "rgb_array"), frames=frames)
    print(f"    Steps: {result['steps_taken']}, converged: {result['converged']}, "
          f"dist: {result['final_distance_m']*100:.1f} cm")

    raw = env.unwrapped._get_obs()
    ee_at_grasp = np.asarray(raw["observation"][:3])
    print(f"    EE at grasp site: {ee_at_grasp.round(4)}")

    # ── 6. Close gripper ────────────────────────────────────────────────────
    print("\n[6] Closing gripper ...")
    ctrl.set_gripper(env, GRIPPER_CLOSE, hold_steps=25,
                     render=(render_mode == "rgb_array"), frames=frames)
    raw = env.unwrapped._get_obs()
    finger_pos = raw["observation"][9:11]
    print(f"    Finger positions after close: {finger_pos.round(4)}")
    print("    OK")

    # ── 7. Lift block ────────────────────────────────────────────────────────
    lift_target = ee_at_grasp.copy()
    lift_target[2] += LIFT_HEIGHT
    print(f"\n[7] Lifting to: {lift_target.round(4)} ...")
    result = ctrl.move_to(env, lift_target, gripper_cmd=GRIPPER_CLOSE,
                          tol=0.02, max_steps=120,
                          render=(render_mode == "rgb_array"), frames=frames)
    print(f"    Steps: {result['steps_taken']}, converged: {result['converged']}, "
          f"dist: {result['final_distance_m']*100:.1f} cm")

    # ── 8. Evaluate whether block was lifted ─────────────────────────────────
    raw = env.unwrapped._get_obs()
    obj_pos_after = np.asarray(raw["observation"][3:6])
    obj_z_rise = obj_pos_after[2] - obj_pos[2]
    print(f"\n[RESULT] Block Z before lift: {obj_pos[2]:.4f} m")
    print(f"[RESULT] Block Z after  lift: {obj_pos_after[2]:.4f} m")
    print(f"[RESULT] Block rose by      : {obj_z_rise*100:.1f} cm")

    success = obj_z_rise >= LIFT_SUCCESS_THRESH
    if success:
        print(f"\n✅  MILESTONE 1 PASSED — block lifted {obj_z_rise*100:.1f} cm.")
    else:
        print(f"\n❌  MILESTONE 1 FAILED — block only rose {obj_z_rise*100:.1f} cm "
              f"(threshold: {LIFT_SUCCESS_THRESH*100:.1f} cm).")

    # ── Save a GIF if we collected frames ────────────────────────────────────
    if frames:
        try:
            import imageio
            gif_path = os.path.join(ROOT, "results", "milestone1_pick.gif")
            os.makedirs(os.path.dirname(gif_path), exist_ok=True)
            imageio.mimwrite(gif_path, frames, fps=15)
            print(f"[video] Saved {len(frames)} frames → {gif_path}")
        except Exception as e:
            print(f"[video] Could not save GIF: {e}")

    env.close()
    return success


if __name__ == "__main__":
    ok = run_milestone()
    sys.exit(0 if ok else 1)
