"""
Custom MuJoCo sorting scene based on FetchPickAndPlace-v4.

Adds:
  - Overhead RGB-D camera ("overhead_cam") looking straight down at the table.
  - Visual conveyor belt strip on the right half of the table (x ~ 1.39).
  - Up to MAX_BLOCKS_PER_COLOUR (10) blocks per colour (red, green, blue, yellow),
    where block 0 starts on the conveyor and blocks 1..9 wait off-table until
    introduced by simulated conveyor replenishment.
  - Four physically separate, open-top colour-coded collection boxes on the left
    half of the table (x ~ 1.07), each with:
      * Solid bottom (top at z = 0.404 m)
      * Four continuous raised outer walls (3.8 cm tall, z in [0.404, 0.442])
      * No internal dividers (blocks are spread via software placement targets).
"""

import os
import sys
import numpy as np

# Ensure pybind11 compatibility patch is active before importing gymnasium_robotics
try:
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from src.rl.env_utils import apply_mujoco_utils_patch, setup_headless_rendering
    setup_headless_rendering()
    apply_mujoco_utils_patch()
except Exception:
    if sys.platform == "win32":
        os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import gymnasium_robotics
from gymnasium.utils.ezpickle import EzPickle
from gymnasium_robotics.envs.fetch import MujocoFetchEnv


BLOCK_COLOURS = ("red", "green", "blue", "yellow")
MAX_BLOCKS_PER_COLOUR = 10

# Open-top collection box geometry constants (all units in metres)
TRAY_FLOOR_TOP_Z = 0.404
BOX_INNER_X = 0.200              # 20.0 cm interior width
BOX_INNER_Y = 0.260              # 26.0 cm interior length
OUTER_WALL_THICKNESS = 0.008     # 8 mm outer walls
OUTER_WALL_HEIGHT = 0.038        # 3.8 cm tall (z_top = 0.442; keeps blocks inside)

BOX_HALF_X = BOX_INNER_X / 2.0 + OUTER_WALL_THICKNESS  # 0.104 m (20.8 cm outer width)
BOX_HALF_Y = BOX_INNER_Y / 2.0 + OUTER_WALL_THICKNESS  # 0.138 m (27.6 cm outer length)

# RGBA values in MuJoCo (pure, vivid colours for reliable HSV segmentation)
COLOUR_RGBA = {
    "red":    "0.90 0.12 0.12 1",
    "green":  "0.12 0.80 0.18 1",
    "blue":   "0.12 0.25 0.92 1",
    "yellow": "0.95 0.85 0.10 1",
}

# Initial conveyor / sorting-area positions for the primary (index 0) blocks
DEFAULT_BLOCK_POSITIONS = {
    "red":    np.array([1.36, 0.56, 0.425], dtype=np.float32),
    "green":  np.array([1.42, 0.68, 0.425], dtype=np.float32),
    "blue":   np.array([1.35, 0.82, 0.425], dtype=np.float32),
    "yellow": np.array([1.43, 0.93, 0.425], dtype=np.float32),
}

# Destination box centre coordinates (x, y, z_floor_top) — 4 separate boxes along Y
BIN_POSITIONS = {
    "red":    np.array([1.07, 0.30, TRAY_FLOOR_TOP_Z], dtype=np.float32),
    "green":  np.array([1.07, 0.60, TRAY_FLOOR_TOP_Z], dtype=np.float32),
    "blue":   np.array([1.07, 0.90, TRAY_FLOOR_TOP_Z], dtype=np.float32),
    "yellow": np.array([1.07, 1.20, TRAY_FLOOR_TOP_Z], dtype=np.float32),
}

# Software-calculated non-overlapping placement targets inside each open box (6.6 x 6.2 cm pitch)
_X_TARGETS = (-0.066, 0.000, 0.066)
_Y_TARGETS = (-0.093, -0.031, 0.031, 0.093)
BIN_SLOT_OFFSETS = [
    np.array([dx, dy, 0.0], dtype=np.float32)
    for dy in _Y_TARGETS
    for dx in _X_TARGETS
][:MAX_BLOCKS_PER_COLOUR]

# Conveyor spawn bounds (x, y) on the sorting belt
CONVEYOR_BOUNDS = {
    "x": (1.33, 1.45),
    "y": (0.52, 0.96),
    "z": 0.425,
}

# Overhead camera parameters (framed to cover the 0.68 x 1.24 m table & all 4 boxes)
OVERHEAD_CAM_NAME = "overhead_cam"
OVERHEAD_CAM_POS = (1.26, 0.75, 1.75)
OVERHEAD_CAM_FOVY = 48.0

# Home / park position out of the overhead camera's view of the conveyor
ARM_HOME_POS = np.array([1.00, 0.75, 0.72], dtype=np.float32)


def _hidden_pos(c_idx: int, b_idx: int) -> np.ndarray:
    """Far off-scene storage position on floor0 for inactive reserve blocks."""
    return np.array([-5.0 - 0.1 * c_idx, -5.0 - 0.1 * b_idx, 0.025], dtype=np.float32)


def _build_box_xml(colour: str, bpos: np.ndarray, rgba: str) -> str:
    """Build MJCF XML for one open-top rectangular collection box (no dividers)."""
    hx = BOX_HALF_X
    hy = BOX_HALF_Y
    wt = OUTER_WALL_THICKNESS / 2.0
    wh = OUTER_WALL_HEIGHT / 2.0
    wz = 0.004 + wh  # relative to body at z = 0.400 (floor top = 0.404)

    geoms = [
        # Solid bottom (z_top = 0.404)
        f'<geom name="box_{colour}_bottom" pos="0 0 0.002" size="{hx:.4f} {hy:.4f} 0.002" '
        f'type="box" condim="3" rgba="0.16 0.17 0.20 1"/>',
        # 4 continuous raised colour-coded outer walls (3.8 cm tall)
        f'<geom name="box_{colour}_wall_left" pos="{-hx + wt:.4f} 0 {wz:.4f}" '
        f'size="{wt:.4f} {hy:.4f} {wh:.4f}" type="box" condim="3" rgba="{rgba}"/>',
        f'<geom name="box_{colour}_wall_right" pos="{hx - wt:.4f} 0 {wz:.4f}" '
        f'size="{wt:.4f} {hy:.4f} {wh:.4f}" type="box" condim="3" rgba="{rgba}"/>',
        f'<geom name="box_{colour}_wall_front" pos="0 {-hy + wt:.4f} {wz:.4f}" '
        f'size="{hx - 2*wt:.4f} {wt:.4f} {wh:.4f}" type="box" condim="3" rgba="{rgba}"/>',
        f'<geom name="box_{colour}_wall_back" pos="0 {hy - wt:.4f} {wz:.4f}" '
        f'size="{hx - 2*wt:.4f} {wt:.4f} {wh:.4f}" type="box" condim="3" rgba="{rgba}"/>',
    ]

    inner = "\n            ".join(geoms)
    return f"""
        <body name="bin_{colour}" pos="{bpos[0]:.4f} {bpos[1]:.4f} 0.4000">
            {inner}
        </body>"""


def _build_sorting_xml(xml_out_path: str) -> str:
    """Generate a MuJoCo XML file referencing gymnasium_robotics Fetch assets."""
    assets_dir = os.path.join(
        os.path.dirname(gymnasium_robotics.__file__), "envs", "assets"
    ).replace("\\", "/")
    fetch_dir = f"{assets_dir}/fetch"
    stls_dir = f"{assets_dir}/stls/fetch"
    tex_dir = f"{assets_dir}/textures"

    blocks_xml = []
    for c_idx, colour in enumerate(BLOCK_COLOURS):
        rgba = COLOUR_RGBA[colour]
        for b_idx in range(MAX_BLOCKS_PER_COLOUR):
            pos = DEFAULT_BLOCK_POSITIONS[colour] if b_idx == 0 else _hidden_pos(c_idx, b_idx)
            blocks_xml.append(
                f"""
        <body name="block_{colour}_{b_idx}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}">
            <joint name="block_{colour}_{b_idx}:joint" type="free" damping="0.01"/>
            <geom name="block_{colour}_{b_idx}_geom" size="0.025 0.025 0.025" type="box"
                  condim="3" rgba="{rgba}" mass="2"/>
        </body>"""
            )

    boxes_xml = [
        _build_box_xml(colour, BIN_POSITIONS[colour], COLOUR_RGBA[colour])
        for colour in BLOCK_COLOURS
    ]

    cam_pos_str = f"{OVERHEAD_CAM_POS[0]} {OVERHEAD_CAM_POS[1]} {OVERHEAD_CAM_POS[2]}"

    xml_content = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco>
    <compiler angle="radian" coordinate="local" meshdir="{stls_dir}" texturedir="{tex_dir}"></compiler>
    <option timestep="0.002">
        <flag warmstart="enable"></flag>
    </option>

    <include file="{fetch_dir}/shared.xml"></include>

    <worldbody>
        <geom name="floor0" pos="0.8 0.75 0" size="10 10 1" type="plane" condim="3" material="floor_mat"></geom>
        <body name="floor0" pos="0.8 0.75 0">
            <site name="target0" pos="0 0 -0.5" size="0.01 0.01 0.01" rgba="1 0 0 0" type="sphere"></site>
        </body>

        <!-- Overhead RGB-D camera looking straight down (-Z) at the sorting table -->
        <camera name="{OVERHEAD_CAM_NAME}" pos="{cam_pos_str}" euler="0 0 0" fovy="{OVERHEAD_CAM_FOVY}"/>

        <include file="{fetch_dir}/robot.xml"></include>

        <body pos="1.25 0.75 0.2" name="table0">
            <geom size="0.34 0.62 0.2" type="box" mass="2000" material="table_mat"></geom>
        </body>

        <!-- Visual conveyor / sorting zone strip on right side of table -->
        <body name="conveyor_belt" pos="1.39 0.75 0.4005">
            <geom name="conveyor_belt_geom" size="0.10 0.28 0.0005" type="box"
                  contype="0" conaffinity="0" rgba="0.22 0.24 0.26 1"/>
        </body>

        <!-- Hidden dummy object0 required by MujocoFetchEnv -->
        <body name="object0" pos="-0.6 0.1 0.025">
            <joint name="object0:joint" type="free" damping="0.01"></joint>
            <geom size="0.025 0.025 0.025" type="box" condim="3" name="object0" rgba="0.5 0.5 0.5 0" mass="2"></geom>
            <site name="object0" pos="0 0 0" size="0.01 0.01 0.01" rgba="1 0 0 0" type="sphere"></site>
        </body>

        <!-- Coloured sorting blocks (10 per colour; 1 active + 9 reserve for replenishment) -->
        {"".join(blocks_xml)}

        <!-- Four separate open-top colour-coded collection boxes -->
        {"".join(boxes_xml)}

        <light directional="true" ambient="0.3 0.3 0.3" diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2"
               castshadow="false" pos="1.28 0.75 3" dir="0 0 -1" name="light0"></light>
    </worldbody>

    <actuator>
        <position ctrllimited="true" ctrlrange="0 0.2" joint="robot0:l_gripper_finger_joint" kp="30000" name="robot0:l_gripper_finger_joint" user="1"></position>
        <position ctrllimited="true" ctrlrange="0 0.2" joint="robot0:r_gripper_finger_joint" kp="30000" name="robot0:r_gripper_finger_joint" user="1"></position>
    </actuator>
</mujoco>
"""
    os.makedirs(os.path.dirname(xml_out_path), exist_ok=True)
    with open(xml_out_path, "w", encoding="utf-8") as f:
        f.write(xml_content)
    return xml_out_path


class FetchSortingEnv(MujocoFetchEnv, EzPickle):
    """Fetch 7-DOF manipulator environment extended with multi-colour blocks,
    4 open-top colour-coded collection boxes, a conveyor zone, and an overhead RGB-D camera.
    """

    def __init__(self, render_mode: str = "rgb_array", width: int = 480, height: int = 480, **kwargs):
        xml_path = _build_sorting_xml(
            os.path.join(os.path.dirname(__file__), "sorting_scene.xml")
        )
        initial_qpos = {
            "robot0:slide0": 0.405,
            "robot0:slide1": 0.48,
            "robot0:slide2": 0.0,
            "object0:joint": [-0.6, 0.1, 0.025, 1.0, 0.0, 0.0, 0.0],
        }
        self._next_reserve_idx: dict[str, int] = {c: 1 for c in BLOCK_COLOURS}
        MujocoFetchEnv.__init__(
            self,
            model_path=xml_path,
            has_object=True,
            block_gripper=False,
            n_substeps=20,
            gripper_extra_height=0.2,
            target_in_the_air=False,
            target_offset=0.0,
            obj_range=0.15,
            target_range=0.15,
            distance_threshold=0.05,
            initial_qpos=initial_qpos,
            reward_type="sparse",
            render_mode=render_mode,
            width=width,
            height=height,
            **kwargs,
        )
        EzPickle.__init__(self, render_mode=render_mode, width=width, height=height, **kwargs)

    def _reset_sim(self):
        ok = super()._reset_sim()
        self._set_joint_qpos_direct("object0:joint", [-0.6, 0.1, 0.025, 1.0, 0.0, 0.0, 0.0])
        self._next_reserve_idx = {c: 1 for c in BLOCK_COLOURS}

        for c_idx, colour in enumerate(BLOCK_COLOURS):
            for b_idx in range(MAX_BLOCKS_PER_COLOUR):
                is_active = (b_idx == 0)
                self._set_block_active(colour, b_idx, active=is_active)
                pos = DEFAULT_BLOCK_POSITIONS[colour] if is_active else _hidden_pos(c_idx, b_idx)
                self._set_joint_qpos_direct(
                    f"block_{colour}_{b_idx}:joint",
                    [float(pos[0]), float(pos[1]), float(pos[2]), 1.0, 0.0, 0.0, 0.0],
                )
        mujoco.mj_forward(self.model, self.data)
        return ok

    def _set_block_active(self, colour: str, b_idx: int, active: bool):
        """Reserve blocks keep full collision from XML compile time; positioning
        at (-5, -5, 0.025) isolates inactive blocks from robot, table, and camera.
        """
        pass

    def _set_joint_qpos_direct(self, joint_name: str, qpos_vals):
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        addr = self.model.jnt_qposadr[jnt_id]
        self.data.qpos[addr:addr + 7] = qpos_vals
        dof_addr = self.model.jnt_dofadr[jnt_id]
        self.data.qvel[dof_addr:dof_addr + 6] = 0.0

    def get_all_block_positions(self) -> dict[str, list[np.ndarray]]:
        """Ground-truth positions of all blocks per colour (evaluation ONLY)."""
        out: dict[str, list[np.ndarray]] = {}
        for colour in BLOCK_COLOURS:
            out[colour] = []
            for b_idx in range(MAX_BLOCKS_PER_COLOUR):
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"block_{colour}_{b_idx}")
                out[colour].append(self.data.xpos[body_id].copy().astype(np.float32))
        return out

    def get_block_positions(self) -> dict[str, np.ndarray]:
        """Ground-truth position of the primary (index 0) block per colour (evaluation ONLY)."""
        return {c: self.get_all_block_positions()[c][0] for c in BLOCK_COLOURS}

    def get_bin_positions(self) -> dict[str, np.ndarray]:
        """Return destination box centre coordinates for each colour."""
        return {c: BIN_POSITIONS[c].copy() for c in BLOCK_COLOURS}

    def get_bin_slot_position(self, colour: str, slot_idx: int) -> np.ndarray:
        """Return a software-calculated non-overlapping target inside *colour*'s box."""
        if slot_idx < 0 or slot_idx >= MAX_BLOCKS_PER_COLOUR:
            raise ValueError(f"Box slot {slot_idx} out of range [0, {MAX_BLOCKS_PER_COLOUR - 1}].")
        base = BIN_POSITIONS[colour].copy()
        return base + BIN_SLOT_OFFSETS[slot_idx]

    def get_blocks_in_box(self, colour: str) -> list[np.ndarray]:
        """Evaluation-only: return positions of all blocks of *colour* physically inside its box."""
        box_center = BIN_POSITIONS[colour]
        inner_hx = BOX_INNER_X / 2.0 - 0.015
        inner_hy = BOX_INNER_Y / 2.0 - 0.015
        in_box: list[np.ndarray] = []
        for pos in self.get_all_block_positions()[colour]:
            if (
                abs(pos[0] - box_center[0]) <= inner_hx
                and abs(pos[1] - box_center[1]) <= inner_hy
                and 0.418 <= pos[2] <= 0.460
            ):
                in_box.append(pos)
        return in_box

    def verify_block_in_compartment(self, colour: str, slot_idx: int) -> tuple[bool, float]:
        """Evaluation-only check: verify a block of *colour* settled cleanly inside its
        assigned collection box (not in another box, not stacked, not overlapping).
        Returns (is_valid, xy_error_cm).
        """
        target = self.get_bin_slot_position(colour, slot_idx)
        in_box_positions = self.get_blocks_in_box(colour)

        best_err_cm = float("inf")
        for pos in in_box_positions:
            err_cm = float(np.linalg.norm(pos[:2] - target[:2])) * 100.0
            if err_cm < best_err_cm:
                best_err_cm = err_cm

        # Ensure no two blocks in the box overlap (min XY separation >= 4.5 cm)
        no_overlap = True
        for i in range(len(in_box_positions)):
            for j in range(i + 1, len(in_box_positions)):
                if float(np.linalg.norm(in_box_positions[i][:2] - in_box_positions[j][:2])) < 0.045:
                    no_overlap = False
                    break

        return (len(in_box_positions) > 0 and no_overlap), (best_err_cm if best_err_cm < float("inf") else 99.9)

    def can_replenish(self, colour: str) -> bool:
        """True if a reserve block of *colour* is still available to spawn."""
        return self._next_reserve_idx.get(colour, MAX_BLOCKS_PER_COLOUR) < MAX_BLOCKS_PER_COLOUR

    def respawn_block(self, colour: str, pos_xy: tuple[float, float] | None = None) -> np.ndarray | None:
        """Simulated conveyor replenishment: spawns the next reserve block of *colour*
        onto the conveyor belt (discrete teleportation, not physically animated belt motion).
        Returns None if reserve blocks for *colour* are exhausted.
        """
        idx = self._next_reserve_idx.get(colour, MAX_BLOCKS_PER_COLOUR)
        if idx >= MAX_BLOCKS_PER_COLOUR:
            return None
        if pos_xy is None:
            pos = DEFAULT_BLOCK_POSITIONS[colour].copy()
        else:
            pos = np.array([pos_xy[0], pos_xy[1], CONVEYOR_BOUNDS["z"]], dtype=np.float32)
        self._set_block_active(colour, idx, active=True)
        self._set_joint_qpos_direct(
            f"block_{colour}_{idx}:joint",
            [float(pos[0]), float(pos[1]), float(pos[2]), 1.0, 0.0, 0.0, 0.0],
        )
        self._next_reserve_idx[colour] = idx + 1
        mujoco.mj_forward(self.model, self.data)
        return pos
