"""
Lightweight OpenCV RGB-D vision pipeline for multi-colour block detection
and 3D localization.

Designed for edge portability (Raspberry Pi / Jetson Nano):
  - Pure OpenCV HSV colour segmentation + morphological filtering.
  - Contour centroid extraction + median depth sampling.
  - Pinhole camera back-projection to 3D world coordinates.
  - Depth-based height filtering to reject flat table/bin/floor regions.
"""

from dataclasses import dataclass
import numpy as np
import cv2


# OpenCV HSV bounds: H in [0, 179], S in [0, 255], V in [0, 255]
HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [
        ((0, 90, 80), (10, 255, 255)),
        ((170, 90, 80), (179, 255, 255)),
    ],
    "green": [
        ((40, 80, 80), (85, 255, 255)),
    ],
    "blue": [
        ((95, 80, 80), (130, 255, 255)),
    ],
    "yellow": [
        ((20, 90, 100), (38, 255, 255)),
    ],
}

# BGR colours for OpenCV annotation
DRAW_BGR: dict[str, tuple[int, int, int]] = {
    "red":    (40, 40, 240),
    "green":  (40, 200, 40),
    "blue":   (240, 100, 40),
    "yellow": (30, 220, 240),
}

BLOCK_HALF_SIZE = 0.025  # 5 cm cube -> half height = 2.5 cm


@dataclass
class DetectedBlock:
    colour: str
    pixel_uv: tuple[int, int]
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    area_px: float
    depth_m: float
    top_world_xyz: np.ndarray        # (3,) top surface in world frame
    center_world_xyz: np.ndarray     # (3,) estimated block centre in world frame


class BlockVisionDetector:
    """Detects coloured blocks in aligned RGB-D frames and localizes them in 3D."""

    def __init__(
        self,
        min_area_px: float = 150.0,
        max_area_px: float = 5000.0,
        min_world_z: float = 0.420,
        max_world_z: float = 0.650,
        sorting_x_min: float = 1.24,
        sorting_x_max: float = 1.52,
    ):
        self.min_area_px = float(min_area_px)
        self.max_area_px = float(max_area_px)
        self.min_world_z = float(min_world_z)
        self.max_world_z = float(max_world_z)
        self.sorting_x_min = float(sorting_x_min)
        self.sorting_x_max = float(sorting_x_max)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        camera,
        restrict_to_sorting_zone: bool = True,
    ) -> list[DetectedBlock]:
        """Detect visible blocks from an (rgb, depth_m) pair.

        Never uses simulator ground-truth positions.
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h_img, w_img = depth_m.shape[:2]
        detections: list[DetectedBlock] = []

        for colour, ranges in HSV_RANGES.items():
            mask = np.zeros((h_img, w_img), dtype=np.uint8)
            for low, high in ranges:
                mask |= cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if not (self.min_area_px <= area <= self.max_area_px):
                    continue

                M = cv2.moments(cnt)
                if M["m00"] <= 0:
                    continue
                cu = int(round(M["m10"] / M["m00"]))
                cv_px = int(round(M["m01"] / M["m00"]))
                cu = max(0, min(w_img - 1, cu))
                cv_px = max(0, min(h_img - 1, cv_px))

                # Median depth in a 5x5 patch around centroid for robustness
                u0, u1 = max(0, cu - 2), min(w_img, cu + 3)
                v0, v1 = max(0, cv_px - 2), min(h_img, cv_px + 3)
                d_val = float(np.median(depth_m[v0:v1, u0:u1]))

                top_world = camera.pixel_to_world(float(cu), float(cv_px), d_val)

                # Height filter: reject flat floor / bin badges
                if not (self.min_world_z <= top_world[2] <= self.max_world_z):
                    continue

                # Optional ROI filter: only pick blocks in the sorting/conveyor zone
                if restrict_to_sorting_zone and not (self.sorting_x_min <= top_world[0] <= self.sorting_x_max):
                    continue

                center_world = top_world.copy()
                center_world[2] -= BLOCK_HALF_SIZE

                x, y, bw, bh = cv2.boundingRect(cnt)
                detections.append(
                    DetectedBlock(
                        colour=colour,
                        pixel_uv=(cu, cv_px),
                        bbox=(x, y, bw, bh),
                        area_px=area,
                        depth_m=d_val,
                        top_world_xyz=top_world,
                        center_world_xyz=center_world,
                    )
                )

        return detections

    @staticmethod
    def annotate(rgb: np.ndarray, detections: list[DetectedBlock]) -> np.ndarray:
        """Draw bounding boxes, centroids, and 3D coordinates onto an RGB image."""
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for det in detections:
            bgr = DRAW_BGR.get(det.colour, (255, 255, 255))
            x, y, w, h = det.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), bgr, 2)
            cv2.circle(vis, det.pixel_uv, 4, (255, 255, 255), -1)
            cx, cy, cz = det.center_world_xyz
            label = f"{det.colour.upper()} ({cx:.2f},{cy:.2f},{cz:.2f})"
            cv2.putText(
                vis,
                label,
                (max(2, x - 15), max(14, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                bgr,
                1,
                cv2.LINE_AA,
            )
        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
