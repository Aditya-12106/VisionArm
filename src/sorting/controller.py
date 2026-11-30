"""
Proportional Cartesian controller for FetchPickAndPlace-v4.

Action space: Box(-1, 1, (4,), float32)
  action[0:3] = Δx, Δy, Δz  (end-effector displacement, ~0.05 m per step per unit)
  action[3]   = gripper command  (+1 = open, -1 = close / squeeze)

The controller drives the end-effector to a Cartesian waypoint and
optionally holds a gripper command.
"""

import time
import numpy as np


# Safe tabletop workspace bounds for the 7-DOF Fetch arm in FetchSortingEnv
REACHABLE_WORKSPACE = {
    "x": (0.95, 1.55),
    "y": (0.15, 1.35),
    "z": (0.40, 0.78),
}


def is_reachable(target_pos: np.ndarray, bounds: dict = REACHABLE_WORKSPACE) -> bool:
    """Return True if *target_pos* (x, y, z) lies within the robot's reachable workspace."""
    p = np.asarray(target_pos, dtype=np.float32).flatten()
    if p.shape[0] != 3:
        return False
    return bool(
        bounds["x"][0] <= p[0] <= bounds["x"][1]
        and bounds["y"][0] <= p[1] <= bounds["y"][1]
        and bounds["z"][0] <= p[2] <= bounds["z"][1]
    )


class CartesianController:
    """Proportional controller for Cartesian end-effector positioning.

    Parameters
    ----------
    k : float
        Proportional gain (default 10.0 — tuned for FetchPickAndPlace step scale).
    tol : float
        Position tolerance in metres to declare convergence.
    max_steps : int
        Maximum steps before giving up on a waypoint.
    """

    def __init__(self, k: float = 10.0, tol: float = 0.02, max_steps: int = 100):
        self.k = float(k)
        self.tol = float(tol)
        self.max_steps = int(max_steps)

    # ------------------------------------------------------------------
    # Low-level
    # ------------------------------------------------------------------

    def compute_action(
        self,
        current_pos: np.ndarray,
        target_pos: np.ndarray,
        gripper_cmd: float = 0.0,
    ) -> np.ndarray:
        """Return a 4-D action vector toward *target_pos*.

        gripper_cmd: +1.0 = open, -1.0 = close (held at this value each step).
        """
        delta = np.asarray(target_pos, dtype=np.float32) - np.asarray(current_pos, dtype=np.float32)
        action_xyz = np.clip(self.k * delta, -1.0, 1.0)
        action = np.zeros(4, dtype=np.float32)
        action[:3] = action_xyz
        action[3] = float(gripper_cmd)
        return action

    def at_target(self, current_pos: np.ndarray, target_pos: np.ndarray) -> bool:
        """True if the end-effector is within self.tol of target_pos."""
        return float(np.linalg.norm(
            np.asarray(current_pos) - np.asarray(target_pos)
        )) < self.tol

    # ------------------------------------------------------------------
    # High-level
    # ------------------------------------------------------------------

    def move_to(
        self,
        env,
        target_pos,
        gripper_cmd: float = 0.0,
        tol: float | None = None,
        max_steps: int | None = None,
        render: bool = False,
        frames: list | None = None,
    ) -> dict:
        """Step the environment until the gripper reaches *target_pos*.

        Parameters
        ----------
        env         : Gymnasium environment (FetchPickAndPlace-v4).
        target_pos  : (3,) target Cartesian position in world frame.
        gripper_cmd : Gripper command to hold during motion (+1 open, -1 close).
        tol         : Override convergence threshold (m).
        max_steps   : Override maximum steps.
        render      : Whether to call env.render() each step.
        frames      : If a list is provided, rendered frames are appended.

        Returns
        -------
        dict with keys: steps_taken, converged, final_distance_m
        """
        tol = tol if tol is not None else self.tol
        max_steps = max_steps if max_steps is not None else self.max_steps
        target = np.asarray(target_pos, dtype=np.float32)

        obs = env.unwrapped._get_obs() if hasattr(env.unwrapped, "_get_obs") else None

        for step in range(max_steps):
            # Get current EE position from observation
            raw_obs = env.unwrapped._get_obs()
            ee_pos = np.asarray(raw_obs["observation"][:3], dtype=np.float32)

            if np.linalg.norm(ee_pos - target) < tol:
                if render and frames is not None:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                return {
                    "steps_taken": step,
                    "converged": True,
                    "final_distance_m": float(np.linalg.norm(ee_pos - target)),
                }

            action = self.compute_action(ee_pos, target, gripper_cmd)
            env.step(action)

            if getattr(env.unwrapped, "render_mode", None) == "human":
                mr = getattr(env.unwrapped, "mujoco_renderer", None)
                viewer = getattr(mr, "viewer", None) if mr is not None else None
                if viewer is not None:
                    viewer._render_every_frame = True
                    win = getattr(viewer, "window", None)
                    if win is not None:
                        try:
                            import glfw
                            if glfw.get_current_context() != win:
                                glfw.make_context_current(win)
                        except Exception:
                            pass
                time.sleep(0.015)

            if render and frames is not None:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

        # Final distance
        raw_obs = env.unwrapped._get_obs()
        ee_pos = np.asarray(raw_obs["observation"][:3], dtype=np.float32)
        return {
            "steps_taken": max_steps,
            "converged": False,
            "final_distance_m": float(np.linalg.norm(ee_pos - target)),
        }

    def set_gripper(
        self,
        env,
        gripper_cmd: float,
        hold_steps: int = 15,
        render: bool = False,
        frames: list | None = None,
    ):
        """Hold a gripper command for *hold_steps* steps without moving EE.

        gripper_cmd: +1.0 = open, -1.0 = close.
        """
        raw_obs = env.unwrapped._get_obs()
        ee_pos = np.asarray(raw_obs["observation"][:3], dtype=np.float32)
        for _ in range(hold_steps):
            action = self.compute_action(ee_pos, ee_pos, gripper_cmd)
            env.step(action)
            if getattr(env.unwrapped, "render_mode", None) == "human":
                mr = getattr(env.unwrapped, "mujoco_renderer", None)
                viewer = getattr(mr, "viewer", None) if mr is not None else None
                if viewer is not None:
                    viewer._render_every_frame = True
                    win = getattr(viewer, "window", None)
                    if win is not None:
                        try:
                            import glfw
                            if glfw.get_current_context() != win:
                                glfw.make_context_current(win)
                        except Exception:
                            pass
                time.sleep(0.015)
            if render and frames is not None:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
