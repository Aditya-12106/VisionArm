# Vision-Guided Multi-Colour Block Sorting Using a Simulated 7-DOF Robotic Manipulator

## Overview

VisionArm implements a software-based, vision-guided autonomous block-sorting system in **MuJoCo** using a custom `FetchSortingEnv` built on the **7-DOF Fetch robotic manipulator** (`MujocoFetchEnv` / `FetchPickAndPlace-v4` base).

Given a sorting instruction such as:

```text
Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks
```

the system:
1. Parses the requested block colours and quantities (`1–10` or `one`–`ten`).
2. Parks the robotic arm out of the overhead camera's view.
3. Captures aligned RGB and metric depth images from a virtual overhead RGB-D camera.
4. Detects visible coloured blocks (`red`, `green`, `blue`, `yellow`) using classical OpenCV HSV colour segmentation and estimates their 3D world coordinates via median depth sampling and pinhole back-projection.
5. Performs a preliminary Cartesian workspace-bounds check and executes sequential Cartesian pick-and-place waypoints using the Fetch parallel-jaw gripper to sort only the requested blocks into matching colour-coded open-top collection boxes.
6. Simulates conveyor replenishment by spawning reserve blocks when a requested colour is unavailable, re-detects them via the RGB-D camera, verifies physical placement inside the target box, and updates inventory counts.

---

## System Architecture

```mermaid
flowchart TD
    A["User Instruction (e.g. 'Sort 2 red blocks and 3 blue blocks')"] --> B["Task Parser (task_parser.py)"]
    B --> C["Park Arm & Capture Overhead RGB-D (camera.py)"]
    C --> D["OpenCV HSV + Median Depth Localization (vision.py)"]
    D --> E{"Requested Colour Visible on Conveyor?"}
    E -- "Yes" --> F["Workspace Bounds Check (controller.py)"]
    F --> G["Sequential Waypoint Pick-and-Place (planner.py)"]
    G --> H["Post-Placement Verification & Inventory (scene.py / inventory.py)"]
    H --> I{"More Blocks Needed?"}
    E -- "No" --> J{"Reserve Available (max 10/colour)?"}
    J -- "Yes" --> K["Simulated Conveyor Replenishment (scene.py)"]
    K --> C
    J -- "No" --> L["Record Unavailable & Print Summary"]
    I -- "Yes" --> E
    I -- "No" --> L
```

---

## Robot & Simulation Environment

- **Simulator:** MuJoCo `4.0.0` via `gymnasium==1.4.0` and `gymnasium-robotics==1.4.2`.
- **Standard vs. Custom Environment:** Standard `FetchPickAndPlace-v4` provides a single block (`object0`) and a single target site. Our custom `FetchSortingEnv` (`src/sorting/scene.py`, subclassing `MujocoFetchEnv`) extends the Fetch simulation with up to 10 blocks per colour, four open-top collection boxes, an overhead RGB-D camera, and conveyor-area replenishment logic.
- **Manipulator & Control Interface:** The Fetch robot's **7-DOF** refers to its **7 revolute arm joints**. The full model also includes **1 prismatic torso-lift joint** and **2 prismatic parallel-jaw gripper fingers**. It is controlled through a 4D Cartesian action interface:
  - `X` displacement (`dx`)
  - `Y` displacement (`dy`)
  - `Z` displacement (`dz`)
  - Gripper control (`gripper_cmd`: `+1.0` open, `-1.0` close)

  This is **not** direct joint-angle control; the Fetch/MuJoCo framework resolves the underlying robot kinematics internally.
- **Scene (`src/sorting/scene.py`):**
  - Tabletop (`table0`: `0.68 × 1.24 m`, centered at `(1.25, 0.75, 0.2)`) with a visual conveyor strip (`x ≈ 1.39`) and 4 physically separate open-top colour-coded collection boxes along `x = 1.07 m`, `y ∈ {0.30, 0.60, 0.90, 1.20}`.
  - Each collection box has a `20.0 × 26.0 cm` interior (`BOX_INNER_X = 0.200 m`, `BOX_INNER_Y = 0.260 m`, `520.0 cm²` floor area), `21.6 × 27.6 cm` outer dimensions (`BOX_HALF_X = 0.108 m`, `BOX_HALF_Y = 0.138 m`), a solid `4 mm` bottom (`z_top = 0.404 m`), four continuous `8 mm`-thick, `3.8 cm`-tall outer walls (`z ∈ [0.404, 0.442]`), and **no internal dividers**.
  - Reserve capacity is **10 blocks per colour in total** (`MAX_BLOCKS_PER_COLOUR = 10` for `red`, `green`, `blue`, `yellow`): `1` initial block (`index 0`) starts on the conveyor, while `9` reserve blocks (`indices 1..9`) rest off-scene on `floor0` at `(-5.0 - 0.1 * c_idx, -5.0 - 0.1 * b_idx, 0.025)` until introduced by simulated conveyor replenishment.
  - Non-overlapping software placement targets (`BIN_SLOT_OFFSETS`, `6.6 × 6.2 cm` pitch: `dx ∈ {-0.066, 0.000, +0.066}`, `dy ∈ {-0.093, -0.031, +0.031, +0.093}`, first 10 targets used) spread up to 10 blocks across each collection box's interior without stacking.
  - Conveyor replenishment is simulated via discrete block spawning (`respawn_block`), **not** physically animated belt motion.

---

## Lightweight Perception Pipeline and Edge Deployment Considerations

- **Overhead RGB-D Camera (`src/sorting/camera.py`):**
  - `OverheadRGBDCamera` renders aligned `480×480` RGB frames and metric depth buffers from `overhead_cam` at `(1.26, 0.75, 1.75)` with `fovy = 48°`.
  - Creates a fresh offscreen `mujoco.Renderer` per capture and restores any active GLFW context so it never conflicts with the interactive `--human` viewer window.
  - `pixel_to_world()` back-projects pixel coordinates `(u, v)` and metric depth into 3D world coordinates using pinhole intrinsics and camera extrinsics (`cam_xpos`, `cam_xmat`).
- **Classical Computer Vision (`src/sorting/vision.py`):**
  - Uses classical OpenCV computer vision — **not** a CNN or deep-learning object detector:
    1. RGB-to-HSV conversion (`cv2.cvtColor`)
    2. Per-colour HSV thresholding (`cv2.inRange`)
    3. Morphological open/close filtering (`cv2.morphologyEx`)
    4. Contour detection (`cv2.findContours`)
    5. Centroid extraction (`cv2.moments`)
    6. Median depth sampling in a `5×5` patch around each centroid
    7. 3D coordinate back-projection (`camera.pixel_to_world`), world-height filtering (`0.420 <= z <= 0.650 m`), sorting-zone ROI filtering (`1.24 <= x <= 1.52 m`), and subtracting `BLOCK_HALF_SIZE = 0.025 m` to estimate the 3D block centre.
  - Simulator ground-truth positions are used **only** for post-hoc evaluation, never as perception input.
- **Edge Deployment Status:**
  - The OpenCV pipeline is designed with potential portability to Raspberry Pi and NVIDIA Jetson Nano in mind.
  - However, the complete system was tested **only on a Windows laptop**. Raspberry Pi and Jetson Nano deployment has **not** been tested, no TensorRT deployment was performed, and laptop processing times must **not** be treated as edge-device performance.

---

## Manipulation, Planning & Inventory

- **Cartesian Controller (`src/sorting/controller.py`):**
  - `CartesianController` drives the end-effector to Cartesian targets using proportional control (`k = 10.0`) and holds the parallel-jaw gripper command (`+1.0` open, `-1.0` close).
  - `is_reachable()` performs preliminary Cartesian workspace-bounds checking (`REACHABLE_WORKSPACE`: `x: [0.95, 1.55]`, `y: [0.15, 1.35]`, `z: [0.40, 0.78]`) before waypoint execution. It does **not** perform full inverse-kinematics or collision-free path validation.
- **Pick-and-Place Planner (`src/sorting/planner.py`):**
  - Executes a 9-stage waypoint sequence: `open gripper` → `hover above block` → `descend` → `close gripper` → `lift` → `transport over box` → `descend into box` (`place_z_offset = 0.066 m`) → `release & settle` → `retreat`.
- **Task Parser (`src/sorting/task_parser.py`):**
  - `parse_sorting_request()` uses regex matching (not unrestricted natural-language understanding) and supports:
    - `"all"` (without specific colour names, e.g. `"sort all"`) → 1 block of each colour (`{'red': 1, 'green': 1, 'blue': 1, 'yellow': 1}`)
    - `<qty> <colour>` with numeric (`1–10`) or written (`one`–`ten`) quantities, singular or plural (`block`/`blocks`)
    - `<colour>[:= ]<qty>` (e.g., `"red: 2, blue: five"`)
    - Bare colour names without numbers → 1 each
  - Rejects quantities `<= 0` or above `MAX_BLOCKS_PER_COLOUR = 10` with a `ValueError`.
- **Inventory & Post-Placement Verification (`src/sorting/inventory.py`, `src/sorting/main.py`):**
  - `InventoryManager` tracks sorted block counts per colour and triggers simulated conveyor replenishment when a requested colour is not visible on the conveyor.
  - After each placement, `get_blocks_in_box()` checks which blocks of that colour lie inside the box interior (`|x - bx| <= 0.085 m`, `|y - by| <= 0.115 m`, `0.418 <= z <= 0.460 m`, rejecting stacked blocks at `z ≈ 0.479 m`), and `verify_block_in_compartment()` checks `>= 4.5 cm` pairwise XY separation before incrementing `completed` and `inventory`.
  - **Metrics calculation (`src/sorting/main.py`):**
    - *Mean 3D vision localization error:* Mean Euclidean 3D distance (`||est - gt||_2`) across the 4 initial detections plus 1 sample per replenished block.
    - *Mean CV processing time:* Mean wall-clock duration of `BlockVisionDetector.detect()` calls (1 initial scan + 1 per replenishment re-scan; `n=6` detector invocations in the 9-block run), excluding `cam.capture()` rendering and depth-buffer readback.
    - *Mean box placement XY error:* Minimum 2D XY distance between blocks inside the assigned collection box and the target slot `place_xyz = get_bin_slot_position(colour, slot_idx)`.

---

## Module Structure

| File | Responsibility |
| :--- | :--- |
| `src/rl/env_utils.py` | Inherited MuJoCo `pybind11` enum compatibility patch & GL backend helper |
| `src/sorting/env_setup.py` | Applies `env_utils` compatibility patch and `FetchPickAndPlace-v4` helpers |
| `src/sorting/scene.py` | Custom `FetchSortingEnv` MJCF generation, 4 open-top boxes, reserve blocks, and verification |
| `src/sorting/camera.py` | `OverheadRGBDCamera` RGB-D capture and 3D back-projection |
| `src/sorting/vision.py` | `BlockVisionDetector` HSV segmentation, depth localization, and annotation |
| `src/sorting/controller.py` | `CartesianController` and `is_reachable()` workspace-bounds check |
| `src/sorting/planner.py` | `PickPlacePlanner` sequential waypoint execution |
| `src/sorting/task_parser.py` | Regex-based sorting instruction parser (`1–10` / `one`–`ten`) |
| `src/sorting/inventory.py` | `InventoryManager` for sorted counts and conveyor restocking |
| `src/sorting/main.py` | End-to-end orchestrator, `progress_callback`, HUD overlay, and run-scoped outputs |
| `app/sorting_dashboard.py` | Streamlit demonstration dashboard (Mode A headless replay & Mode B `--human` viewer) |
| `tests/test_sorting.py` | Unit, integration, and regression test suite (17 tests) |
| `tests/test_milestone1.py` | Milestone 1 pick-and-lift verification on `FetchPickAndPlace-v4` |
| `tests/test_human_viewer_diag.py` | Interactive GLFW viewer context & motion diagnostic |
| `tests/test_enum_patch.py` | Regression test for `src/rl/env_utils.py` |

---

## Observed Verification Results (Simulation Only)

- **Unit, Integration & Regression Tests (`tests/test_sorting.py`):** **17/17 passed** in `8.020 s`.
- **9-Block 4-Colour Run (`"Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks"`):**
  - Requested & Completed: `{'red': 2, 'blue': 3, 'yellow': 1, 'green': 3}` (`Unavailable: 0`, `replenish_events: 5`).
  - Mean 3D vision localization error: `2.65 mm (n=9)` | Mean CV processing time: `3.94 ms (n=6)` (6 `BlockVisionDetector.detect()` invocations, excluding MuJoCo rendering & depth capture).
  - Mean box placement XY error: `0.89 cm (n=9)`.

---

## Known Limitations

- **Simulation only:** No physical robot, camera, or edge-device (Raspberry Pi / NVIDIA Jetson Nano) deployment or benchmarking has been performed.
- **Classical CV:** Uses OpenCV HSV thresholding and depth back-projection, not a trained CNN or deep-learning object detector.
- **Preliminary reachability check only:** `is_reachable()` checks Cartesian workspace bounding boxes, not full inverse-kinematics or collision-free path planning.
- **Discrete conveyor replenishment:** `respawn_block()` spawns reserve blocks onto free conveyor coordinates rather than animating physical belt motion.

---

## How to Run

```powershell
# Run unit, integration, and regression tests
.\venv312\Scripts\python.exe tests\test_sorting.py

# Launch Streamlit demonstration dashboard
.\venv312\Scripts\python.exe -m streamlit run app/sorting_dashboard.py

# Run headless end-to-end CLI demo
.\venv312\Scripts\python.exe -m src.sorting.main --task "Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks"

# Run with live interactive MuJoCo GLFW viewer
.\venv312\Scripts\python.exe -m src.sorting.main --task "Sort 2 red blocks and 3 blue blocks" --human
```
