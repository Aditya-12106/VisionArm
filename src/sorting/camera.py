"""
Virtual overhead RGB-D camera for the MuJoCo sorting scene.

Captures aligned RGB (H, W, 3) uint8 and metric Depth (H, W) float32
images from the named MuJoCo camera, and provides pinhole back-projection
from pixel coordinates (u, v, depth) to 3D world coordinates (x, y, z).
"""

import math
import numpy as np
import mujoco


class OverheadRGBDCamera:
    """Aligned RGB-D virtual camera backed by mujoco.Renderer."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cam_name: str = "overhead_cam",
        width: int = 480,
        height: int = 480,
    ):
        self.model = model
        self.data = data
        self.cam_name = cam_name
        self.width = int(width)
        self.height = int(height)

        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if self.cam_id == -1:
            raise ValueError(f"Camera '{cam_name}' not found in MuJoCo model.")

        # Compute pinhole intrinsics from vertical field-of-view
        fovy_deg = float(model.cam_fovy[self.cam_id])
        fovy_rad = math.radians(fovy_deg)
        self.fy = (self.height / 2.0) / math.tan(fovy_rad / 2.0)
        self.fx = self.fy  # square pixels in MuJoCo
        self.cx = (self.width - 1) / 2.0
        self.cy = (self.height - 1) / 2.0

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        """Capture an aligned (rgb, depth_m) pair.

        Creates a fresh offscreen mujoco.Renderer per capture so it never
        conflicts with an active GLFW human-mode viewer window, and restores
        any previously active GLFW context afterwards.

        Returns
        -------
        rgb : (H, W, 3) uint8 array in RGB order.
        depth_m : (H, W) float32 array of metric depth along camera -Z axis (metres).
        """
        prev_ctx = None
        try:
            import glfw
            prev_ctx = glfw.get_current_context()
        except Exception:
            pass

        renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        try:
            renderer.disable_depth_rendering()
            renderer.update_scene(self.data, camera=self.cam_id)
            rgb = renderer.render().copy()

            renderer.enable_depth_rendering()
            renderer.update_scene(self.data, camera=self.cam_id)
            depth_m = renderer.render().copy().astype(np.float32)
            renderer.disable_depth_rendering()
        finally:
            renderer.close()
            if prev_ctx is not None:
                try:
                    import glfw
                    glfw.make_context_current(prev_ctx)
                except Exception:
                    pass

        return rgb, depth_m

    def pixel_to_world(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Back-project pixel (u, v) with metric depth *depth_m* to 3D world coords.

        MuJoCo camera convention:
          +X right, +Y up, -Z forward (optical axis).
        Image pixel convention:
          u right (0..W-1), v down (0..H-1).
        """
        x_cam = (u - self.cx) * depth_m / self.fx
        y_cam = -(v - self.cy) * depth_m / self.fy
        z_cam = -depth_m
        p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)

        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_rot = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        p_world = cam_pos + cam_rot @ p_cam
        return p_world.astype(np.float32)

    def world_to_pixel(self, p_world: np.ndarray) -> tuple[float, float]:
        """Project a 3D world point onto image pixel (u, v) (for visualization/debug)."""
        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_rot = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        p_cam = cam_rot.T @ (np.asarray(p_world, dtype=np.float64) - cam_pos)
        depth_m = -p_cam[2]
        u = self.cx + self.fx * (p_cam[0] / depth_m)
        v = self.cy - self.fy * (p_cam[1] / depth_m)
        return float(u), float(v)

    def close(self):
        pass
