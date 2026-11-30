"""Shared observation features for the model4 defense patch v2 (frozen formulas)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

EPS = 1e-6


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ramp(x, low, high):
    return ((x - low) / (high - low)).clamp(0.0, 1.0)


def sat(v, limit):
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-6)
    return v * (limit / norm).clamp(max=1.0)


def root_matrix(x, z):
    return torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)


def unit(v):
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(EPS)


def points_and_gates(obs, reference, cfg):
    common = cfg["common"]
    points = reference.reshape(1, 5, 5, 9)
    latest = obs[:, 975:1020].reshape(1, 5, 9)
    previous = obs[:, 867:912].reshape(1, 5, 9)
    opponent = obs[:, 1080:1095].reshape(1, 5, 3)
    remaining = obs[:, 1095]
    self_x = latest[:, 0, 3:6]
    self_z = latest[:, 0, 6:9]
    valid = (
        ((torch.linalg.vector_norm(self_x, dim=-1) - 1.0).abs() <= common["axes_norm_error_max"])
        & ((torch.linalg.vector_norm(self_z, dim=-1) - 1.0).abs() <= common["axes_norm_error_max"])
        & ((self_x * self_z).sum(-1).abs() <= common["axes_dot_error_max"])
    )
    x = unit(self_x)
    z = unit(self_z)
    r_hp = root_matrix(x, z)
    opponent_h = torch.matmul(r_hp, opponent[:, 0].unsqueeze(-1)).squeeze(-1)
    horizontal = opponent_h[:, :2]
    distance = torch.linalg.vector_norm(horizontal, dim=-1)
    u = horizontal / distance.clamp_min(EPS).unsqueeze(-1)
    tangent = torch.stack((-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])), dim=-1)
    elapsed = (float(cfg["evaluation"]["duration_s"]) - remaining).clamp_min(0.0)
    front = ramp(u[:, 0], *common["front_cosine_rise"])
    settle = ramp(elapsed, *common["settling_seconds"])
    near = ramp(distance, *common["distance_rise_m"]) * (1.0 - ramp(distance, *common["distance_fall_m"]))
    F = front * settle * near
    wrist_p = opponent[:, 1:3]
    rho = []
    for center, radius in zip(common["threat_centers_P_m"], common["threat_radii_m"]):
        center_t = opponent.new_tensor(center)
        distance_to_center = torch.linalg.vector_norm(wrist_p - center_t, dim=-1)
        rho.append(ramp(radius + common["threat_margin_m"] - distance_to_center, 0.0, common["threat_transition_m"]))
    rho = torch.stack(rho, dim=-1)  # (1, hand, center)
    risk = rho.reshape(1, -1).amax(dim=-1)
    return {
        "latest": latest, "previous": previous, "opponent": opponent,
        "points": points, "self_x": self_x, "self_z": self_z, "valid": valid,
        "r_hp": r_hp, "u": u, "tangent": tangent, "distance": distance,
        "F": F, "risk": risk, "rho": rho,
    }


def future_axes(points):
    x = unit(points[:, :, 0, 3:6])
    z = unit(points[:, :, 0, 6:9])
    return root_matrix(x, z)
