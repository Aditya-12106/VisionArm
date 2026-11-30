"""
Environment setup utilities for the sorting project.

Applies the pybind11 compatibility patch from the existing repo,
configures MuJoCo rendering for the current OS, and provides a
factory function for FetchPickAndPlace-v4.
"""

import os
import sys
import numpy as np

# ── Apply pybind11 compatibility patch from existing repo ────────────────────
try:
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from src.rl.env_utils import apply_mujoco_utils_patch, setup_headless_rendering
    setup_headless_rendering()
    apply_mujoco_utils_patch()
except Exception:
    # Patch unavailable — still set a sensible GL backend
    if sys.platform == "win32":
        os.environ.setdefault("MUJOCO_GL", "glfw")
    elif sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")

import gymnasium as gym
import gymnasium_robotics

# Register Gymnasium-Robotics envs once at import time
_registered = False
def _ensure_registered():
    global _registered
    if not _registered:
        gym.register_envs(gymnasium_robotics)
        _registered = True


# ── Workspace bounds (from existing env_utils, adjusted for PickAndPlace) ──

# FetchPickAndPlace table surface is at z ≈ 0.42 m in world frame.
# Reachable object region is roughly the same as FetchReach.
WORKSPACE_BOUNDS = {
    "x": (1.10, 1.55),
    "y": (0.50, 1.00),
    "z": (0.42, 0.75),
}


def make_pick_env(
    render_mode: str = "rgb_array",
    width: int = 480,
    height: int = 480,
    seed: int = 42,
) -> gym.Env:
    """Create and reset a FetchPickAndPlace-v4 environment.

    Parameters
    ----------
    render_mode : "rgb_array" (headless) or "human" (live window).
    width, height : render resolution.
    seed : reset seed.

    Returns
    -------
    env : reset Gymnasium environment.
    obs : initial observation dict.
    info : initial info dict.
    """
    _ensure_registered()
    try:
        env = gym.make(
            "FetchPickAndPlace-v4",
            render_mode=render_mode,
            width=width,
            height=height,
        )
    except TypeError:
        # Older gymnasium-robotics versions may not accept width/height
        env = gym.make("FetchPickAndPlace-v4", render_mode=render_mode)

    obs, info = env.reset(seed=seed)
    return env, obs, info


def get_ee_pos(env: gym.Env) -> np.ndarray:
    """Return current end-effector (gripper) position (3,) in world frame."""
    raw = env.unwrapped._get_obs()
    return np.asarray(raw["observation"][:3], dtype=np.float32)


def get_object_pos(env: gym.Env) -> np.ndarray:
    """Return position of the primary manipulated object (3,) in world frame."""
    raw = env.unwrapped._get_obs()
    return np.asarray(raw["observation"][3:6], dtype=np.float32)


def get_full_obs(env: gym.Env) -> dict:
    """Return raw MuJoCo observation dict with all fields."""
    return env.unwrapped._get_obs()
