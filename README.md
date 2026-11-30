# VisionArm — Vision-Guided Multi-Colour Block Sorting

**Vision-Guided Multi-Colour Block Sorting Using a Simulated 7-DOF Robotic Manipulator**

VisionArm is a software-only robotics and computer-vision simulation built in **MuJoCo** using the **7-DOF Fetch robotic manipulator** (`MujocoFetchEnv`). An overhead virtual RGB-D camera observes coloured blocks on a simulated conveyor zone, localizes them in 3D using classical OpenCV HSV colour segmentation and depth back-projection, and guides autonomous Cartesian pick-and-place into four colour-coded open-top collection boxes.

> [!NOTE]
> - **Software-only simulation & platform support:** VisionArm itself was developed and tested successfully on **Windows** using MuJoCo. Upstream `gymnasium-robotics` officially supports and tests **Linux and macOS**; Windows is **not** officially supported by upstream Gymnasium-Robotics. No physical robot hardware is used.
> - **Classical computer vision:** Uses OpenCV HSV thresholding, contour detection, and median depth sampling — **not** a trained CNN or deep-learning object detector.
> - **Edge portability:** The lightweight OpenCV pipeline is designed with potential Raspberry Pi / NVIDIA Jetson Nano portability in mind, but **has not been deployed or benchmarked on physical Raspberry Pi or Jetson hardware**.

---

## Key Features

- **7-DOF Fetch Manipulator (`FetchSortingEnv`):** Extends `gymnasium-robotics` (`MujocoFetchEnv` / `FetchPickAndPlace-v4` base) with a working parallel-jaw gripper and 4D Cartesian displacement control (`[dx, dy, dz, gripper_cmd]`).
- **Four Open-Top Collection Boxes:** Separate `red`, `green`, `blue`, and `yellow` boxes (`20.0 × 26.0 cm` interior, `3.8 cm`-tall walls, no internal dividers), supporting up to **10 blocks per colour** via non-overlapping software placement targets.
- **Overhead Virtual RGB-D Camera:** Captures aligned `480×480` RGB and metric depth images (`OverheadRGBDCamera`) and back-projects pixels into 3D world coordinates (`pixel_to_world()`).
- **Lightweight OpenCV Localization:** `BlockVisionDetector` performs RGB-to-HSV conversion, colour thresholding, morphological filtering, contour centroid extraction, median depth sampling, and world-height filtering. Ground-truth simulator positions are used **only** for post-hoc evaluation.
- **Task-Based Sorting & Replenishment:** `parse_sorting_request()` parses instructions with numeric (`1–10`) or written (`one`–`ten`) quantities (e.g., `"Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks"`). `InventoryManager` tracks sorted counts and triggers simulated conveyor replenishment when a requested colour is unavailable.
- **Streamlit Demonstration Dashboard (`app/sorting_dashboard.py`):** Supports **Mode A** (headless simulation with live progress, annotated detections, and run-scoped GIF replay) and **Mode B** (interactive native MuJoCo GLFW viewer).

---

## System Architecture

```mermaid
flowchart TD
    A["User Instruction (CLI or Streamlit)"] --> B["Task Parser (task_parser.py)"]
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
    J -- "No" --> L["Report Unavailable & Final Summary"]
    I -- "Yes" --> E
    I -- "No" --> L
```

---

## Technology Stack

- **Physics & Simulation:** MuJoCo `4.0.0`, `gymnasium==1.4.0`, `gymnasium-robotics==1.4.2`
- **Computer Vision:** `opencv-python`, `numpy`
- **Frontend & Visualization:** `streamlit`, `imageio`, `imageio-ffmpeg`, `glfw`, `pillow`
- **Python:** `3.12` (`.python-version`)

---

## Installation & Setup (Windows, Python 3.12)

```powershell
# 1. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv venv312
.\venv312\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage

### 1. Streamlit Demonstration Dashboard
```powershell
.\venv312\Scripts\python.exe -m streamlit run app/sorting_dashboard.py
```

### 2. Command-Line Sorting Simulation
```powershell
# Headless run (saves run-scoped GIF & detection images under results/runs/)
.\venv312\Scripts\python.exe -m src.sorting.main --task "Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks"

# Interactive native MuJoCo GLFW viewer
.\venv312\Scripts\python.exe -m src.sorting.main --task "Sort 2 red blocks and 3 blue blocks" --human
```

### 3. Automated Tests
```powershell
# Unit, integration, and regression suite (17 tests)
.\venv312\Scripts\python.exe tests\test_sorting.py
```

---

## Observed Simulation Results

Recorded on a Windows laptop CPU (`results/runs/run_1796071621137/` and `tests/test_sorting.py`):

- **Test Suite (`tests/test_sorting.py`):** **17/17 passed** (task parsing, workspace-bounds checks, 40-slot reachability, non-overlapping targets, >3 replenishment, and `Sort 3 green blocks` end-to-end regression).
- **9-Block 4-Colour Run (`"Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks"`):**
  - **Completed:** `red: 2/2`, `blue: 3/3`, `yellow: 1/1`, `green: 3/3` (`total_sorted: 9`, `unavailable: 0`, `replenish_events: 5`).
  - **Mean 3D vision localization error:** `2.65 mm (n=9)`
  - **Mean CV processing time:** `3.94 ms (n=6)` *(6 `BlockVisionDetector.detect()` invocations; excludes MuJoCo rendering & depth-buffer readback)*
  - **Mean box placement XY error:** `0.89 cm (n=9)`

---

## Limitations

- **Simulation only:** No physical robotic arm, camera, or embedded hardware deployment; simulation metrics do not represent physical-world accuracy.
- **No edge benchmarking:** Raspberry Pi and NVIDIA Jetson Nano deployment and FPS have not been measured.
- **Preliminary reachability check only:** `is_reachable()` checks Cartesian workspace bounding boxes, not full inverse-kinematics or collision-free path planning.
- **Discrete conveyor replenishment:** `respawn_block()` spawns reserve blocks onto free conveyor coordinates rather than animating physical belt motion.
- **Capacity & perception scope:** Maximum capacity is `10` blocks per colour; assumes a fixed overhead camera, known sorting ROI, and separated visible blocks (no stack detection or full-occlusion handling).

---

## Detailed Documentation

For full architectural details, module responsibilities, and coordinate specifications, see [docs/SORTING_PROJECT.md](docs/SORTING_PROJECT.md) and [docs/ENUM_DIAGNOSTICS.md](docs/ENUM_DIAGNOSTICS.md).

---

## Attribution & License

VisionArm was adapted from the open-source repository [Saksham-19-cyber/voice-robot-arm-edge](https://github.com/Saksham-19-cyber/voice-robot-arm-edge/) (MIT License — see [LICENSE](LICENSE)).

Specifically, VisionArm reuses:
- **`src/rl/env_utils.py`** (MuJoCo `pybind11` enum compatibility patch and headless/OSMesa rendering setup; documented in [docs/ENUM_DIAGNOSTICS.md](docs/ENUM_DIAGNOSTICS.md) and tested in `tests/test_enum_patch.py`).

All sorting, RGB-D camera, OpenCV localization, task-parsing, open-top box scene, replenishment, and Streamlit sorting dashboard components (`src/sorting/`, `app/sorting_dashboard.py`, `tests/test_sorting.py`) were developed for VisionArm.
