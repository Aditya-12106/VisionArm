"""
Minimal diagnostic test for interactive MuJoCo human viewer motion.

Verifies:
  1. FetchSortingEnv opens in human mode.
  2. OverheadRGBDCamera.capture() preserves the GLFW window context.
  3. Robot arm moves smoothly between two distinct Cartesian targets.
  4. End-effector position, joint qpos, and simulation time advance.
  5. GLFW context stays bound to the live viewer window.

Run with:
    venv312\\Scripts\\python.exe tests\\test_human_viewer_diag.py
"""

import os
import sys
import ctypes
import numpy as np
import glfw

def _ptr_val(win):
    return ctypes.cast(win, ctypes.c_void_p).value if win is not None else None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.sorting.scene import FetchSortingEnv
from src.sorting.camera import OverheadRGBDCamera
from src.sorting.controller import CartesianController


def main():
    env = FetchSortingEnv(render_mode="human", width=480, height=480)
    env.reset(seed=42)
    env.render()

    viewer = env.unwrapped.mujoco_renderer.viewer
    print("Initial viewer window :", _ptr_val(viewer.window))
    print("Initial GLFW context  :", _ptr_val(glfw.get_current_context()))
    assert _ptr_val(glfw.get_current_context()) == _ptr_val(viewer.window), "Viewer GLFW context not active!"

    # Capture RGB-D frame and verify GLFW context is restored
    cam = OverheadRGBDCamera(env.model, env.data, width=480, height=480)
    rgb, depth = cam.capture()
    print("After cam.capture() ctx:", _ptr_val(glfw.get_current_context()))
    assert _ptr_val(glfw.get_current_context()) == _ptr_val(viewer.window), "cam.capture() broke viewer GLFW context!"

    ctrl = CartesianController(k=10.0, tol=0.015, max_steps=60)
    raw0 = env.unwrapped._get_obs()
    ee0 = raw0["observation"][:3].copy()
    t0 = float(env.data.time)
    q0 = env.data.qpos[:7].copy()

    pos_a = np.array([1.15, 0.55, 0.62], dtype=np.float32)
    pos_b = np.array([1.42, 0.90, 0.52], dtype=np.float32)

    print(f"\nInitial EE pos : {ee0.round(4)} | sim_time={t0:.3f}s")
    r1 = ctrl.move_to(env, pos_a, gripper_cmd=1.0)
    ee1 = env.unwrapped._get_obs()["observation"][:3].copy()
    print(f"After Target A : {ee1.round(4)} | steps={r1['steps_taken']} | sim_time={env.data.time:.3f}s")

    r2 = ctrl.move_to(env, pos_b, gripper_cmd=-1.0)
    ee2 = env.unwrapped._get_obs()["observation"][:3].copy()
    q2 = env.data.qpos[:7].copy()
    print(f"After Target B : {ee2.round(4)} | steps={r2['steps_taken']} | sim_time={env.data.time:.3f}s")

    delta_ee = float(np.linalg.norm(ee2 - ee1))
    delta_q = float(np.linalg.norm(q2 - q0))
    print(f"\nEE displacement A->B: {delta_ee:.4f} m | Joint qpos delta: {delta_q:.4f}")
    assert delta_ee > 0.30, f"EE did not move far enough: {delta_ee}"
    assert env.data.time > t0, "Simulation time did not advance!"
    assert _ptr_val(glfw.get_current_context()) == _ptr_val(viewer.window), "Viewer GLFW context lost after motion!"
    print("PASS: Simulation state advanced and viewer GLFW context remained active.")

    cam.close()
    env.close()


if __name__ == "__main__":
    main()
