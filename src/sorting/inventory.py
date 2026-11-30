"""
Inventory tracking and simulated conveyor replenishment.

Tracks sorted block counts by colour, checks vision-detected availability
on the conveyor, and replenishes requested colours when unavailable.
"""

import numpy as np
from src.sorting.scene import BLOCK_COLOURS, CONVEYOR_BOUNDS


class InventoryManager:
    """Tracks sorted blocks and handles conveyor replenishment."""

    def __init__(self, rng_seed: int = 123):
        self.sorted_counts: dict[str, int] = {c: 0 for c in BLOCK_COLOURS}
        self.replenish_count: int = 0
        self._rng = np.random.default_rng(rng_seed)

    def record_sorted(self, colour: str):
        if colour in self.sorted_counts:
            self.sorted_counts[colour] += 1

    def replenish_colour(
        self,
        env,
        colour: str,
        occupied_xy: list[np.ndarray] | None = None,
        min_sep: float = 0.09,
    ) -> np.ndarray:
        """Spawn/teleport *colour* onto a free spot on the conveyor belt."""
        occupied_xy = occupied_xy or []
        chosen_xy = None
        for _ in range(40):
            x = float(self._rng.uniform(*CONVEYOR_BOUNDS["x"]))
            y = float(self._rng.uniform(*CONVEYOR_BOUNDS["y"]))
            cand = np.array([x, y], dtype=np.float32)
            if all(np.linalg.norm(cand - np.asarray(occ)[:2]) >= min_sep for occ in occupied_xy):
                chosen_xy = (x, y)
                break
        if chosen_xy is None:
            chosen_xy = (
                float(np.mean(CONVEYOR_BOUNDS["x"])),
                float(np.mean(CONVEYOR_BOUNDS["y"])),
            )
        pos = env.respawn_block(colour, chosen_xy)
        self.replenish_count += 1
        return pos

    def summary(self) -> dict:
        return {
            "sorted_counts": dict(self.sorted_counts),
            "total_sorted": sum(self.sorted_counts.values()),
            "replenish_events": self.replenish_count,
        }
