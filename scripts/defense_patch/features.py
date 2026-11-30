"""Frozen observation/feature helpers for the model4 defense patch v1.

Only public observation fields are used. No opponent history, velocity, phase,
future frame, contact label or evaluator internals are introduced.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

EPS = 1e-6
CONTROL_DT_S = 0.02
FUTURE_S = (0.02, 0.04, 0.06, 0.08, 0.10)
HORIZON_SCALE = (0.2, 0.4, 0.6, 0.8, 1.0)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rise(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return ((x - low) / (high - low)).clamp(0.0, 1.0)


def sat(v: torch.Tensor, limit: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(EPS)
    return v * (limit / norm).clamp(max=1.0)


def root_matrix(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Orthonormalised root frame columns [X, cross(Z,X), Z]."""
    y = torch.cross(z, x, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def latest_pose(obs: torch.Tensor):
    """Return latest/previous self point matrices, opponent points, remaining time."""
    latest = obs[:, 975:1020].reshape(1, 5, 9)
    previous = obs[:, 867:912].reshape(1, 5, 9)
    opponent = obs[:, 1080:1095].reshape(1, 5, 3)
    remaining = obs[:, 1095]
    return latest, previous, opponent, remaining


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(EPS)


def features(obs: torch.Tensor, reference: torch.Tensor, cfg: dict):
    common = cfg["common"]
    latest, previous, opponent, remaining = latest_pose(obs)
    points = reference.reshape(1, 5, 5, 9)

    self_x = _unit(latest[:, 0, 3:6])
    self_z = _unit(latest[:, 0, 6:9])
    r_hp = root_matrix(self_x, self_z)  # P -> H

    opponent_root_p = opponent[:, 0]
    opponent_root_h = torch.matmul(r_hp, opponent_root_p.unsqueeze(-1)).squeeze(-1)
    horizontal = opponent_root_h[:, :2]
    distance = torch.linalg.vector_norm(horizontal, dim=-1)
    u_h = horizontal / distance.clamp_min(EPS).unsqueeze(-1)
    u_h3 = torch.cat((u_h, torch.zeros_like(distance)[:, None]), dim=-1)

    g_front = rise(u_h[:, 0], common["front_gate_cosine_off"], common["front_gate_cosine_full"])
    elapsed = (float(cfg["evaluation"]["duration_s"]) - remaining).clamp_min(0.0)
    settling = common["settling_seconds"]
    g_settle = rise(elapsed, settling[0], settling[1])
    g_near = (distance >= common["minimum_root_distance_m"]).to(obs.dtype)

    wrist_p = opponent[:, 1:3]  # two opponent wrists in P
    threat_scores = []
    for center, radius in zip(common["threat_centers_P_m"], common["threat_radii_m"]):
        center_tensor = opponent.new_tensor(center)
        spacing = torch.linalg.vector_norm(wrist_p - center_tensor, dim=-1)
        margin = radius + common["threat_margin_m"] - spacing
        threat_scores.append(rise(margin, 0.0, common["threat_transition_m"]))
    hand_threat = torch.stack(threat_scores, dim=-1).amax(dim=-1)  # (1,2)
    risk = hand_threat.amax(dim=-1)  # (1,)
    denom = hand_threat.sum(dim=-1, keepdim=True) + common["epsilon"]
    e_star_p = (hand_threat[..., None] * wrist_p).sum(dim=1) / denom
    e_star_h = torch.matmul(r_hp, e_star_p.unsqueeze(-1)).squeeze(-1)

    # Current and planned wrist relative motion, in H and projected on u_H.
    rel_current = latest[:, 1:3, :3] - latest[:, 0:1, :3]
    rel_previous = previous[:, 1:3, :3] - previous[:, 0:1, :3]
    v_current_h = (rel_current - rel_previous) / CONTROL_DT_S
    rel_planned_p = points[:, :, 1:3, :3] - points[:, :, 0:1, :3]
    rel_planned_h = torch.matmul(rel_planned_p, r_hp.transpose(-1, -2))
    v_planned_h = (rel_planned_h[:, -1] - rel_planned_h[:, 0]) / (
        FUTURE_S[-1] - FUTURE_S[0]
    )
    v_h = torch.maximum(
        (v_current_h * u_h3[:, None, :]).sum(dim=-1),
        (v_planned_h * u_h3[:, None, :]).sum(dim=-1),
    )
    extension_current = (rel_current * u_h3[:, None, :]).sum(dim=-1)
    extension_planned = (rel_planned_h * u_h3[:, None, :]).sum(dim=-1).amax(dim=1)
    extension = torch.maximum(extension_current, extension_planned)
    attack = torch.maximum(
        rise(v_h, *common["attack_velocity_gate_m_s"]),
        rise(extension, *common["attack_extension_gate_m"]),
    )
    availability = 1.0 - attack

    # Root future frame for body-frame guard anchors.
    root_x = _unit(points[:, :, 0, 3:6])
    root_z = _unit(points[:, :, 0, 6:9])
    r_root = root_matrix(root_x, root_z)
    return {
        "latest": latest,
        "previous": previous,
        "opponent": opponent,
        "remaining": remaining,
        "points": points,
        "r_hp": r_hp,
        "distance": distance,
        "u_h": u_h,
        "u_h3": u_h3,
        "g_front": g_front,
        "g_settle": g_settle,
        "g_near": g_near,
        "risk": risk,
        "hand_threat": hand_threat,
        "e_star_p": e_star_p,
        "e_star_h": e_star_h,
        "attack": attack,
        "availability": availability,
        "r_root": r_root,
    }


def make_probes(count_angles: int = 37) -> list[np.ndarray]:
    """Legal public-observation probes; not training data and not match evidence."""
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "upstream/HoloMotion"))
    from holoboxing.evaluation.runtime.upper import neutral_observation

    neutral = neutral_observation()
    probes: list[np.ndarray] = []
    for angle in np.linspace(-np.pi, np.pi, count_angles):
        for radius in (0.30, 0.70, 1.30):
            for remaining in (59.8, 30.0, 5.0):
                obs = neutral.copy()
                points = obs[:, 1080:1095].reshape(1, 5, 3)
                delta = np.array(
                    [radius * np.cos(angle), radius * np.sin(angle), 0.0], np.float32
                ) - points[:, 0]
                obs[:, 1080:1095] = (points + delta[None, None, :]).reshape(1, 15)
                obs[:, 1095] = remaining
                probes.append(obs)
    base = neutral.copy()
    # Near-coincidence and rear-opponent identity probes.
    for radius in (0.05, 0.10, 0.20):
        obs = base.copy()
        points = obs[:, 1080:1095].reshape(1, 5, 3)
        points[...] = points[:, 0:1]
        points[0, 0, 0] = -radius
        obs[:, 1080:1095] = points.reshape(1, 15)
        probes.append(obs)
    # Threat placements: opponent wrists close to the two geometric centres.
    for remaining in (30.0, 5.0):
        for distance in (0.45, 0.55, 0.70, 0.80):
            for dx in (-0.05, 0.0, 0.05):
                obs = base.copy()
                points = obs[:, 1080:1095].reshape(1, 5, 3)
                points[:, 1] = np.array([0.08 + dx, 0.0, 0.25], np.float32)
                points[:, 2] = np.array([0.04 + dx, 0.0, 0.45], np.float32)
                points[:, 0] = np.array([distance, 0.0, 0.0], np.float32)
                obs[:, 1080:1095] = points.reshape(1, 15)
                obs[:, 1095] = remaining
                probes.append(obs)
    # Asymmetric threat for the one-wrist guard selection.
    for remaining in (30.0, 5.0):
        obs = base.copy()
        points = obs[:, 1080:1095].reshape(1, 5, 3)
        points[:, 1] = np.array([0.08, 0.05, 0.25], np.float32)
        points[:, 2] = np.array([0.35, 0.45, 0.30], np.float32)
        points[:, 0] = np.array([0.55, 0.0, 0.0], np.float32)
        obs[:, 1080:1095] = points.reshape(1, 15)
        obs[:, 1095] = remaining
        probes.append(obs)
    # Both arms already extended/attacking: both G and D must be suppressed.
    for remaining in (30.0, 5.0):
        obs = base.copy()
        latest = obs[:, 975:1020].reshape(1, 5, 9)
        previous = obs[:, 867:912].reshape(1, 5, 9)
        latest[:, 1, 0] = 0.65
        latest[:, 2, 0] = 0.70
        previous[:, 1, 0] = 0.65
        previous[:, 2, 0] = 0.70
        obs[:, 975:1020] = latest.reshape(1, 45)
        obs[:, 867:912] = previous.reshape(1, 45)
        points = obs[:, 1080:1095].reshape(1, 5, 3)
        points[:, 1] = np.array([0.08, 0.0, 0.25], np.float32)
        points[:, 2] = np.array([0.04, 0.0, 0.45], np.float32)
        points[:, 0] = np.array([0.55, 0.0, 0.0], np.float32)
        obs[:, 1080:1095] = points.reshape(1, 15)
        obs[:, 1095] = remaining
        probes.append(obs)
    # Static repeated history (all ten self frames equal).
    obs = base.copy()
    obs[:, 972:1080] = obs[:, 972:1080]
    for start in range(0, 972, 108):
        obs[:, start : start + 108] = obs[:, 972:1080]
    probes.append(obs)
    return probes
