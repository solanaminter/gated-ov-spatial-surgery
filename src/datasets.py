"""3D Spatial Reference-Frame & Camera-Pose SE(3) Benchmark Dataset.

Generates multi-step 3D trajectories combining:
  - Non-commutative SO(3) rotations (yaw, pitch, roll) in Y-up right-handed coordinates
  - 3D camera translations
  - Egocentric (intrinsic body-frame) vs Allocentric (extrinsic world-frame) reference frames
    including mid-sequence frame switches
  - Persistent 3D landmark object identity (presented only at INIT token t=0)
  - Exact counterfactual yaw-inverted sequence pairs for causal OV-circuit surgery
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

NUM_OBJ_CLASSES = 8
OBJ_CLASS_NAMES = [
    "Beacon",
    "Monolith",
    "Pyramid",
    "Torus",
    "Octahedron",
    "Prism",
    "Sphere",
    "Cylinder",
]
INPUT_DIM = 20  # [is_init, is_ego, is_allo, sin/cos(yaw,pitch,roll), dx,dy,dz, obj_onehot(8)]


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_yxz_to_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Right-handed Y-up SO(3) rotation: R = R_y(yaw) @ R_x(pitch) @ R_z(roll)."""
    return rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)


def rot_matrix_to_6d(R: np.ndarray) -> np.ndarray:
    """Continuous 6D rotation representation (first two columns of R)."""
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def rot6d_to_matrix_torch(rot6d: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt projection from 6D representation to SO(3) rotation matrices.

    Args:
        rot6d: (..., 6) tensor
    Returns:
        (..., 3, 3) orthogonal rotation matrices with det = +1
    """
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / (a1.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = a2 - proj
    b2 = b2 / (b2.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def geodesic_error_deg_torch(R_pred: torch.Tensor, R_true: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) geodesic angular error in degrees."""
    R_diff = torch.matmul(R_pred.transpose(-1, -2), R_true)
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_theta) * (180.0 / math.pi)


def matrix_to_yaw_rad_torch(R: torch.Tensor) -> torch.Tensor:
    """Extract yaw angle (around Y axis) from a Y-up rotation matrix."""
    # Forward axis is -Z column: R[:, 2] = [sin(yaw)*cos(pitch), -sin(pitch), cos(yaw)*cos(pitch)]
    return torch.atan2(R[..., 0, 2], R[..., 2, 2])


def rollout_sequence(
    frames: np.ndarray,
    dyaws: np.ndarray,
    dpitches: np.ndarray,
    drolls: np.ndarray,
    dtrans: np.ndarray,
    obj_pos_0: np.ndarray,
    obj_class: int,
    max_seq_len: int,
) -> Dict[str, np.ndarray]:
    """Simulate exact SE(3) kinematics and pack into padded tensors."""
    T = len(frames)
    L = T + 1  # token 0 is INIT, tokens 1..T are motion steps

    x = np.zeros((max_seq_len, INPUT_DIM), dtype=np.float32)
    mask = np.zeros((max_seq_len,), dtype=np.float32)
    step_mask = np.zeros((max_seq_len,), dtype=np.float32)

    # Targets at each token position
    target_rot6d = np.zeros((max_seq_len, 6), dtype=np.float32)
    target_cam_pos = np.zeros((max_seq_len, 3), dtype=np.float32)
    target_rel_pos = np.zeros((max_seq_len, 3), dtype=np.float32)
    target_cum_yaw = np.zeros((max_seq_len, 2), dtype=np.float32)  # [sin, cos]
    target_obj_cls = np.full((max_seq_len,), obj_class, dtype=np.int64)
    target_frame = np.zeros((max_seq_len,), dtype=np.int64)

    # Initial state at t=0
    R_cam = np.eye(3, dtype=np.float64)
    p_cam = np.zeros(3, dtype=np.float64)
    p_obj = obj_pos_0.astype(np.float64).copy()
    cum_yaw = 0.0

    # Token 0: INIT
    init_frame = int(frames[0])
    x[0, 0] = 1.0  # is_init
    x[0, 1] = 1.0 if init_frame == 0 else 0.0
    x[0, 2] = 1.0 if init_frame == 1 else 0.0
    x[0, 9:12] = p_obj.astype(np.float32)
    x[0, 12 + obj_class] = 1.0
    mask[0] = 1.0
    target_rot6d[0] = rot_matrix_to_6d(R_cam)
    target_cam_pos[0] = p_cam.astype(np.float32)
    target_rel_pos[0] = (R_cam.T @ (p_obj - p_cam)).astype(np.float32)
    target_cum_yaw[0] = [0.0, 1.0]
    target_frame[0] = init_frame

    for t in range(T):
        idx = t + 1
        f = int(frames[t])
        dyaw = float(dyaws[t])
        dpitch = float(dpitches[t])
        droll = float(drolls[t])
        dt = dtrans[t].astype(np.float64)

        R_delta = euler_yxz_to_matrix(dyaw, dpitch, droll)

        if f == 0:
            # EGOCENTRIC (intrinsic body frame): right-multiply rotation, body-frame translation
            R_cam = R_cam @ R_delta
            p_cam = p_cam + (R_cam @ dt)
        else:
            # ALLOCENTRIC (extrinsic world frame): left-multiply rotation, world-frame translation
            R_cam = R_delta @ R_cam
            p_cam = p_cam + dt

        cum_yaw += dyaw
        p_rel = R_cam.T @ (p_obj - p_cam)

        # Pack step token
        x[idx, 0] = 0.0
        x[idx, 1] = 1.0 if f == 0 else 0.0
        x[idx, 2] = 1.0 if f == 1 else 0.0
        x[idx, 3] = math.sin(dyaw)
        x[idx, 4] = math.cos(dyaw)
        x[idx, 5] = math.sin(dpitch)
        x[idx, 6] = math.cos(dpitch)
        x[idx, 7] = math.sin(droll)
        x[idx, 8] = math.cos(droll)
        x[idx, 9:12] = dt.astype(np.float32)
        # Note: obj_onehot (12:20) is zero at step tokens -> forces attention to INIT token!

        mask[idx] = 1.0
        step_mask[idx] = 1.0
        target_rot6d[idx] = rot_matrix_to_6d(R_cam)
        target_cam_pos[idx] = p_cam.astype(np.float32)
        target_rel_pos[idx] = p_rel.astype(np.float32)
        target_cum_yaw[idx] = [math.sin(cum_yaw), math.cos(cum_yaw)]
        target_frame[idx] = f

    return {
        "x": x,
        "mask": mask,
        "step_mask": step_mask,
        "seq_len": np.int64(L),
        "target_rot6d": target_rot6d,
        "target_cam_pos": target_cam_pos,
        "target_rel_pos": target_rel_pos,
        "target_cum_yaw": target_cum_yaw,
        "target_obj_cls": target_obj_cls,
        "target_frame": target_frame,
        "obj_pos_0": obj_pos_0.astype(np.float32),
        "obj_class": np.int64(obj_class),
    }


class SpatialFrameDataset(Dataset):
    """Dataset of 3D SE(3) spatial reference-frame sequences with paired yaw-flip counterfactuals."""

    def __init__(
        self,
        n_samples: int,
        min_steps: int,
        max_steps: int,
        max_seq_len: int = 16,
        max_angle_deg: float = 35.0,
        max_switches: int = 1,
        seed: int = 42,
        include_counterfactual: bool = False,
    ):
        self.n_samples = n_samples
        self.max_seq_len = max_seq_len
        self.include_counterfactual = include_counterfactual

        rng = np.random.default_rng(seed)
        max_rad = math.radians(max_angle_deg)

        records: List[Dict[str, np.ndarray]] = []
        cf_records: List[Dict[str, np.ndarray]] = []

        for _ in range(n_samples):
            T = int(rng.integers(min_steps, max_steps + 1))
            init_frame = int(rng.integers(0, 2))
            frames = np.full(T, init_frame, dtype=np.int64)

            n_switches = int(rng.integers(0, max_switches + 1))
            if n_switches > 0 and T >= 3:
                switch_pts = sorted(
                    rng.choice(np.arange(1, T), size=min(n_switches, T - 1), replace=False)
                )
                cur = init_frame
                for sp in switch_pts:
                    cur = 1 - cur
                    frames[sp:] = cur

            # Sample SO(3) increments: yaw is slightly more prominent so yaw circuits are rich
            dyaws = rng.uniform(-max_rad, max_rad, size=T)
            dpitches = rng.uniform(-0.65 * max_rad, 0.65 * max_rad, size=T)
            drolls = rng.uniform(-0.5 * max_rad, 0.5 * max_rad, size=T)
            dtrans = rng.uniform(-0.9, 0.9, size=(T, 3))
            obj_pos_0 = rng.uniform(-2.5, 2.5, size=(3,))
            obj_class = int(rng.integers(0, NUM_OBJ_CLASSES))

            rec = rollout_sequence(
                frames, dyaws, dpitches, drolls, dtrans, obj_pos_0, obj_class, max_seq_len
            )
            records.append(rec)

            if include_counterfactual:
                # Counterfactual: negate yaw ONLY, keep pitch/roll/trans/frame/object identical
                cf_rec = rollout_sequence(
                    frames, -dyaws, dpitches, drolls, dtrans, obj_pos_0, obj_class, max_seq_len
                )
                cf_records.append(cf_rec)

        self.data = {
            k: torch.from_numpy(np.stack([r[k] for r in records], axis=0))
            for k in records[0].keys()
        }
        if include_counterfactual:
            self.cf_data = {
                k: torch.from_numpy(np.stack([r[k] for r in cf_records], axis=0))
                for k in cf_records[0].keys()
            }
        else:
            self.cf_data = None

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.data.items()}
        if self.cf_data is not None:
            for k in ["x", "target_rot6d", "target_cam_pos", "target_rel_pos", "target_cum_yaw"]:
                item[f"cf_{k}"] = self.cf_data[k][idx]
        return item


def build_showcase_scenes(max_seq_len: int = 16) -> List[Dict]:
    """Build 5 curated, visually compelling 3D scenes for the Three.js OV-Circuit Telescope."""
    scenes = []

    # 1. Egocentric Spiral Ascent (pure EGO, smooth yaw sweep + upward spiral)
    T = 10
    frames = np.zeros(T, dtype=np.int64)
    dyaws = np.full(T, math.radians(24.0))
    dpitches = np.linspace(math.radians(-8.0), math.radians(12.0), T)
    drolls = np.sin(np.linspace(0, math.pi, T)) * math.radians(8.0)
    dtrans = np.stack(
        [np.full(T, 0.12), np.full(T, 0.18), np.full(T, -0.55)], axis=-1
    )
    obj_pos_0 = np.array([0.0, 1.2, -2.2])
    scenes.append(
        {
            "id": "ego-spiral",
            "name": "Egocentric Spiral Orbit",
            "description": "Camera orbits in intrinsic body-frame coordinates around a Beacon landmark.",
            "frame_label": "Egocentric (Body Frame)",
            "rec": rollout_sequence(frames, dyaws, dpitches, drolls, dtrans, obj_pos_0, 0, max_seq_len),
            "cf_rec": rollout_sequence(frames, -dyaws, dpitches, drolls, dtrans, obj_pos_0, 0, max_seq_len),
        }
    )

    # 2. Mid-Trajectory Frame Switch (EGO -> ALLO at step 5)
    T = 10
    frames = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    dyaws = np.array([22, 22, 20, 18, 15, -24, -24, -22, -20, -18], dtype=np.float64) * (math.pi / 180.0)
    dpitches = np.array([6, 5, 4, 2, 0, -6, -6, -4, -3, -2], dtype=np.float64) * (math.pi / 180.0)
    drolls = np.zeros(T)
    dtrans = np.array(
        [
            [0.15, 0.08, -0.52],
            [0.15, 0.08, -0.52],
            [0.12, 0.10, -0.50],
            [0.10, 0.10, -0.48],
            [0.08, 0.08, -0.45],
            [0.45, 0.12, -0.25],
            [0.45, 0.12, -0.25],
            [0.42, 0.10, -0.22],
            [0.38, 0.08, -0.20],
            [0.35, 0.05, -0.18],
        ],
        dtype=np.float64,
    )
    obj_pos_0 = np.array([1.2, 0.8, -2.0])
    scenes.append(
        {
            "id": "frame-switch",
            "name": "Ego-to-Allo Frame Switch",
            "description": "Switches from intrinsic camera-frame motion to extrinsic world-frame motion at step 5.",
            "frame_label": "Frame Switch (Ego -> Allo)",
            "rec": rollout_sequence(frames, dyaws, dpitches, drolls, dtrans, obj_pos_0, 2, max_seq_len),
            "cf_rec": rollout_sequence(frames, -dyaws, dpitches, drolls, dtrans, obj_pos_0, 2, max_seq_len),
        }
    )

    # 3. Allocentric World-Frame Sweep
    T = 10
    frames = np.ones(T, dtype=np.int64)
    dyaws = np.full(T, math.radians(-26.0))
    dpitches = np.sin(np.linspace(0, 2 * math.pi, T)) * math.radians(14.0)
    drolls = np.cos(np.linspace(0, 2 * math.pi, T)) * math.radians(10.0)
    dtrans = np.stack(
        [
            np.cos(np.linspace(0, 1.5 * math.pi, T)) * 0.55,
            np.linspace(-0.15, 0.25, T),
            np.sin(np.linspace(0, 1.5 * math.pi, T)) * 0.55,
        ],
        axis=-1,
    )
    obj_pos_0 = np.array([-1.0, 0.5, -1.8])
    scenes.append(
        {
            "id": "allo-sweep",
            "name": "Allocentric World Sweep",
            "description": "Extrinsic world-frame rotation and curved translation past a Torus landmark.",
            "frame_label": "Allocentric (World Frame)",
            "rec": rollout_sequence(frames, dyaws, dpitches, drolls, dtrans, obj_pos_0, 3, max_seq_len),
            "cf_rec": rollout_sequence(frames, -dyaws, dpitches, drolls, dtrans, obj_pos_0, 3, max_seq_len),
        }
    )

    # 4. OOD Long-Horizon Corkscrew (13 steps, beyond train max=8!)
    T = 13
    frames = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    dyaws = np.full(T, math.radians(28.0))
    dpitches = np.full(T, math.radians(8.0))
    drolls = np.full(T, math.radians(-6.0))
    dtrans = np.stack(
        [np.full(T, 0.20), np.full(T, 0.16), np.full(T, -0.46)], axis=-1
    )
    obj_pos_0 = np.array([-0.6, 1.5, -2.4])
    scenes.append(
        {
            "id": "ood-corkscrew",
            "name": "OOD 13-Step Corkscrew",
            "description": "Out-of-distribution 13-step horizon (train max = 8) with double frame switch.",
            "frame_label": "OOD Horizon + Double Switch",
            "rec": rollout_sequence(frames, dyaws, dpitches, drolls, dtrans, obj_pos_0, 4, max_seq_len),
            "cf_rec": rollout_sequence(frames, -dyaws, dpitches, drolls, dtrans, obj_pos_0, 4, max_seq_len),
        }
    )

    return scenes
