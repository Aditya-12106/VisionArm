"""
Sequential waypoint-based pick-and-place planner for the 7-DOF Fetch arm.

Uses CartesianController to execute:
  open -> hover_pick -> descend -> close -> lift -> hover_place -> place -> open -> retreat
"""

import numpy as np
from src.sorting.controller import CartesianController, is_reachable


GRIPPER_OPEN = 1.0
GRIPPER_CLOSE = -1.0


class PickPlacePlanner:
    """Executes sequential Cartesian waypoints for picking and placing blocks."""

    def __init__(
        self,
        controller: CartesianController | None = None,
        hover_offset: float = 0.14,
        grasp_z_offset: float = 0.005,
        place_z_offset: float = 0.066,
    ):
        self.ctrl = controller or CartesianController(k=10.0, tol=0.015, max_steps=120)
        self.hover_offset = float(hover_offset)
        self.grasp_z_offset = float(grasp_z_offset)
        self.place_z_offset = float(place_z_offset)

    def pick_and_place(
        self,
        env,
        pick_xyz: np.ndarray,
        place_xyz: np.ndarray,
        render: bool = False,
        frames: list | None = None,
    ) -> dict:
        """Execute a complete pick-and-place sequence from *pick_xyz* to *place_xyz*."""
        pick_xyz = np.asarray(pick_xyz, dtype=np.float32)
        place_xyz = np.asarray(place_xyz, dtype=np.float32)

        if not is_reachable(pick_xyz):
            return {"completed": False, "reason": f"pick target {pick_xyz.round(3)} outside workspace"}
        if not is_reachable(place_xyz):
            return {"completed": False, "reason": f"place target {place_xyz.round(3)} outside workspace"}

        hover_pick = pick_xyz.copy()
        hover_pick[2] += self.hover_offset

        grasp_pos = pick_xyz.copy()
        grasp_pos[2] += self.grasp_z_offset

        lift_pos = pick_xyz.copy()
        lift_pos[2] += self.hover_offset

        hover_place = place_xyz.copy()
        hover_place[2] += self.hover_offset

        descend_place = place_xyz.copy()
        descend_place[2] += self.place_z_offset

        retreat_pos = place_xyz.copy()
        retreat_pos[2] += self.hover_offset

        # 1. Open gripper
        self.ctrl.set_gripper(env, GRIPPER_OPEN, hold_steps=12, render=render, frames=frames)
        # 2. Hover above block
        self.ctrl.move_to(env, hover_pick, gripper_cmd=GRIPPER_OPEN, render=render, frames=frames)
        # 3. Descend to block
        self.ctrl.move_to(env, grasp_pos, gripper_cmd=GRIPPER_OPEN, tol=0.012, max_steps=100, render=render, frames=frames)
        # 4. Close gripper
        self.ctrl.set_gripper(env, GRIPPER_CLOSE, hold_steps=22, render=render, frames=frames)
        # 5. Lift block
        self.ctrl.move_to(env, lift_pos, gripper_cmd=GRIPPER_CLOSE, render=render, frames=frames)
        # 6. Transport over destination bin
        self.ctrl.move_to(env, hover_place, gripper_cmd=GRIPPER_CLOSE, render=render, frames=frames)
        # 7. Lower into compartment with tight centering tolerance
        self.ctrl.move_to(env, descend_place, gripper_cmd=GRIPPER_CLOSE, tol=0.008, max_steps=120, render=render, frames=frames)
        # 8. Release block and allow it to settle inside compartment
        self.ctrl.set_gripper(env, GRIPPER_OPEN, hold_steps=20, render=render, frames=frames)
        # 9. Retreat up
        r = self.ctrl.move_to(env, retreat_pos, gripper_cmd=GRIPPER_OPEN, render=render, frames=frames)
        return {"completed": True, "final_retreat_dist_m": r["final_distance_m"]}
