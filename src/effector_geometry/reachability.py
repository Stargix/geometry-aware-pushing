"""Static contact search for the Panda scene; failure is not an impossibility proof."""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .geometry import sample_surface
from .model import Tool


def find_contact_pose(model: mujoco.MjModel, tool: Tool, *, candidates: int = 6) -> dict:
    """Try to place sampled tool points near the disk, with fixed home orientation.

    The result only certifies a checked static pose, not an executable trajectory.
    """
    if candidates <= 0:
        raise ValueError("candidates must be positive")
    data = mujoco.MjData(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
    disk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "disk_geom")
    if body_id < 0 or disk_id < 0 or model.nu != 7:
        raise ValueError("Expected the Panda tool-and-disk scene")
    home = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    limits = model.jnt_range[:7]
    data.qpos[:7] = home
    mujoco.mj_forward(model, data)
    orientation = data.xmat[body_id].reshape(3, 3).copy()
    points, _, _ = sample_surface(tool, 512, tool.seed + 9173)
    # Sample across the distal portion rather than assuming one contact point.
    order = np.argsort(points[:, 2])[-max(candidates * 8, candidates) :]
    chosen = points[order[np.linspace(0, len(order) - 1, candidates, dtype=int)]]
    center = data.geom_xpos[disk_id].copy()
    radius = float(model.geom_size[disk_id, 0])
    goal = center + np.array([-radius, 0.0, 0.0])

    def solve(point):
        def residual(q):
            data.qpos[:7] = q
            mujoco.mj_forward(model, data)
            rot = data.xmat[body_id].reshape(3, 3)
            world_point = data.xpos[body_id] + rot @ point
            # Keep the search close to the initial wrist orientation.
            from scipy.spatial.transform import Rotation

            rotation_error = Rotation.from_matrix(orientation.T @ rot).as_rotvec()
            return np.r_[4 * (world_point - goal), 0.15 * rotation_error, 0.005 * (q - home)]

        result = least_squares(
            residual, home, bounds=(limits[:, 0] + 1e-5, limits[:, 1] - 1e-5), max_nfev=100
        )
        data.qpos[:7] = result.x
        mujoco.mj_forward(model, data)
        actual = data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ point
        return result.x, float(np.linalg.norm(actual - goal))

    best = None
    for point in chosen:
        q, error = solve(point)
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        unwanted = []
        for contact in data.contact[: data.ncon]:
            if contact.dist >= -1e-4:
                continue
            names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or ""
                for i in (contact.geom1, contact.geom2)
            ]
            if "disk_geom" in names and "floor" in names:
                continue
            if "disk_geom" in names and any(n.startswith("tool_") for n in names):
                continue
            unwanted.append({"geoms": names, "penetration_m": float(-contact.dist)})
        candidate = {
            "position_error_m": error,
            "joint_positions": q.tolist(),
            "tool_point": point.tolist(),
            "unwanted_contacts": unwanted,
        }
        # Prefer a non-intersecting pose, then the smallest position error.
        if best is None or (bool(unwanted), error) < (
            bool(best["unwanted_contacts"]),
            best["position_error_m"],
        ):
            best = candidate
    return {
        "method": "sampled static IK with penetration check; no trajectory or push validation",
        "candidates": len(chosen),
        "target": goal.tolist(),
        "best": best,
    }
