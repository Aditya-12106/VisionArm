"""
Unit and integration tests for src/sorting/.

Run with:
    venv312\\Scripts\\python.exe tests\\test_sorting.py
"""

import os
import sys
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.sorting.task_parser import parse_sorting_request
from src.sorting.controller import CartesianController, is_reachable
from src.sorting.inventory import InventoryManager
from src.sorting.scene import (
    FetchSortingEnv,
    ARM_HOME_POS,
    BLOCK_COLOURS,
    MAX_BLOCKS_PER_COLOUR,
    BIN_SLOT_OFFSETS,
)
from src.sorting.camera import OverheadRGBDCamera
from src.sorting.vision import BlockVisionDetector
from src.sorting.planner import PickPlacePlanner


class TestTaskParser(unittest.TestCase):
    def test_numeric_instruction(self):
        res = parse_sorting_request("Sort 2 red blocks and 5 blue blocks")
        self.assertEqual(res, {"red": 2, "blue": 5})

    def test_number_words_instruction(self):
        res = parse_sorting_request("Sort two red blocks and five blue blocks")
        self.assertEqual(res, {"red": 2, "blue": 5})

    def test_singular_number_word(self):
        res = parse_sorting_request("Sort one yellow block")
        self.assertEqual(res, {"yellow": 1})

    def test_mixed_numeric_and_words(self):
        res = parse_sorting_request("Sort 2 red blocks and five blue blocks")
        self.assertEqual(res, {"red": 2, "blue": 5})

    def test_three_and_seven_and_ten(self):
        self.assertEqual(
            parse_sorting_request("Sort three green blocks and seven red blocks"),
            {"green": 3, "red": 7},
        )
        self.assertEqual(parse_sorting_request("Sort ten blue blocks"), {"blue": 10})

    def test_colon_format(self):
        res = parse_sorting_request("green: 1, yellow: 2")
        self.assertEqual(res, {"green": 1, "yellow": 2})

    def test_sort_all_available(self):
        res = parse_sorting_request("Sort all available blocks")
        self.assertEqual(res, {c: 1 for c in BLOCK_COLOURS})

    def test_over_capacity_rejected(self):
        with self.assertRaises(ValueError):
            parse_sorting_request("Sort 11 red blocks")
        with self.assertRaises(ValueError):
            parse_sorting_request("Sort twelve blue blocks")

    def test_three_green_regression(self):
        from src.sorting.main import run_task_sorting
        res = run_task_sorting("Sort 3 green blocks", human_render=False, seed=42)
        self.assertTrue(res["all_completed"])
        self.assertEqual(res["requested"], {"green": 3})
        self.assertEqual(res["completed"], {"green": 3})
        self.assertEqual(res["unavailable"], {"green": 0})
        self.assertEqual(res["inventory"]["total_sorted"], 3)
        self.assertEqual(res["inventory"]["replenish_events"], 2)

    def test_four_colour_mixed_regression(self):
        res = parse_sorting_request("Sort 2 red blocks and 3 blue blocks and 1 yellow and 3 green blocks")
        self.assertEqual(res, {"red": 2, "blue": 3, "yellow": 1, "green": 3})
        self.assertEqual(sum(res.values()), 9)

    def test_invalid_colour_raises(self):
        with self.assertRaises(ValueError):
            parse_sorting_request("sort 2 purple blocks")


class TestControllerAndReachability(unittest.TestCase):
    def test_reachability_bounds(self):
        self.assertTrue(is_reachable(np.array([1.35, 0.75, 0.45])))
        self.assertFalse(is_reachable(np.array([2.50, 0.75, 0.45])))
        self.assertFalse(is_reachable(np.array([1.35, 0.75, 0.10])))

    def test_compute_action(self):
        ctrl = CartesianController(k=10.0, tol=0.02)
        act = ctrl.compute_action(np.array([1.3, 0.7, 0.5]), np.array([1.4, 0.7, 0.5]), gripper_cmd=-1.0)
        self.assertEqual(act.shape, (4,))
        self.assertAlmostEqual(float(act[0]), 1.0, places=4)
        self.assertAlmostEqual(float(act[3]), -1.0, places=4)
        self.assertTrue(ctrl.at_target(np.array([1.3, 0.7, 0.5]), np.array([1.305, 0.7, 0.5])))


class TestCapacityAndBinSlots(unittest.TestCase):
    def test_ten_capacity_and_non_overlapping_slots(self):
        self.assertEqual(MAX_BLOCKS_PER_COLOUR, 10)
        self.assertEqual(len(BIN_SLOT_OFFSETS), 10)
        # Every pair of slots must be >= 5.0 cm apart (cube width = 5.0 cm)
        for i in range(len(BIN_SLOT_OFFSETS)):
            for j in range(i + 1, len(BIN_SLOT_OFFSETS)):
                dist = float(np.linalg.norm(BIN_SLOT_OFFSETS[i][:2] - BIN_SLOT_OFFSETS[j][:2]))
                self.assertGreaterEqual(dist, 0.055, f"Slots {i} and {j} overlap: {dist:.4f} m")

    def test_all_bin_slots_reachable(self):
        env = FetchSortingEnv(render_mode="rgb_array", width=320, height=320)
        try:
            env.reset(seed=42)
            for colour in BLOCK_COLOURS:
                for slot_idx in range(MAX_BLOCKS_PER_COLOUR):
                    slot_pos = env.get_bin_slot_position(colour, slot_idx)
                    self.assertTrue(
                        is_reachable(slot_pos),
                        f"{colour} slot {slot_idx} at {slot_pos} outside workspace",
                    )
        finally:
            env.close()


class TestInventoryManager(unittest.TestCase):
    def test_record_and_summary(self):
        inv = InventoryManager(rng_seed=1)
        inv.record_sorted("red")
        inv.record_sorted("red")
        inv.record_sorted("blue")
        s = inv.summary()
        self.assertEqual(s["sorted_counts"]["red"], 2)
        self.assertEqual(s["sorted_counts"]["blue"], 1)
        self.assertEqual(s["total_sorted"], 3)


class TestSceneVisionIntegration(unittest.TestCase):
    def test_scene_camera_vision_and_multi_replenish(self):
        env = FetchSortingEnv(render_mode="rgb_array", width=480, height=480)
        try:
            env.reset(seed=42)
            ctrl = CartesianController(k=10.0, tol=0.02, max_steps=100)
            ctrl.move_to(env, ARM_HOME_POS, gripper_cmd=1.0)

            cam = OverheadRGBDCamera(env.model, env.data, width=480, height=480)
            try:
                rgb, depth = cam.capture()
                self.assertEqual(rgb.shape, (480, 480, 3))
                self.assertEqual(depth.shape, (480, 480))

                detector = BlockVisionDetector()
                detections = detector.detect(rgb, depth, cam, restrict_to_sorting_zone=True)
                self.assertEqual({d.colour for d in detections}, set(BLOCK_COLOURS))

                gt = env.get_block_positions()
                for d in detections:
                    err_mm = float(np.linalg.norm(d.center_world_xyz - gt[d.colour])) * 1000.0
                    self.assertLess(err_mm, 10.0, f"{d.colour} 3D error {err_mm:.2f} mm >= 10 mm")

                # Planner should reject out-of-workspace targets cleanly
                planner = PickPlacePlanner(controller=ctrl)
                bad = planner.pick_and_place(env, np.array([2.5, 0.7, 0.43]), np.array([1.07, 0.39, 0.41]))
                self.assertFalse(bad["completed"])

                # Replenish 5 extra blue blocks (>3 capacity test)
                inv = InventoryManager(rng_seed=42)
                occ = [d.center_world_xyz for d in detections]
                for _ in range(5):
                    pos = inv.replenish_colour(env, "blue", occupied_xy=occ)
                    self.assertIsNotNone(pos)
                    occ.append(pos)
                self.assertEqual(inv.replenish_count, 5)
            finally:
                cam.close()
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
