"""Independent bounded defense patch for the frozen model4 base.

The patch reads only public observation fields and the base target_pose. It
never edits the base graph or uses opponent history/phase/contact labels.
"""
from __future__ import annotations

import torch
from torch import nn

from .features import (
    EPS,
    HORIZON_SCALE,
    features,
    rise,
    sat,
)

SIDE = {"left": 1.0, "right": -1.0}


def _guarded_positions(feat, cfg, reference_points):
    g1 = cfg["G1"]
    gate = feat["g_front"] * feat["g_settle"] * feat["g_near"] * feat["risk"]
    z = feat["e_star_p"][:, 2].clamp(*g1["guard_anchor_body_z_range_m"])
    x = torch.full_like(z, g1["guard_anchor_body_x_m"])
    y = torch.stack(
        (
            torch.full_like(z, g1["guard_anchor_body_abs_y_m"]),
            torch.full_like(z, -g1["guard_anchor_body_abs_y_m"]),
        ),
        dim=1,
    )
    local = torch.stack((x[:, None].expand(-1, 2), y, z[:, None].expand(-1, 2)), dim=-1)
    local_future = torch.matmul(
        feat["r_root"].unsqueeze(2), local[:, None, :, :, None]
    ).squeeze(-1)
    guard_target = feat["points"][:, :, 0:1, :3] + local_future
    wrist = feat["points"][:, :, 1:3, :3]
    raw = guard_target - wrist
    bounded = sat(raw, g1["wrist_offset_norm_limit_m"])
    second = 1  # design's k=1: first future point gets 5 mm, last 25 mm
    hand_distance = torch.linalg.vector_norm(
        guard_target[:, second] - wrist[:, second], dim=-1
    )
    priority = feat["availability"] / (1.0 + hand_distance / 0.10)
    select_l = rise(priority[:, 0] - priority[:, 1], g1["arm_selection_deadband"], g1["arm_selection_ramp"] + g1["arm_selection_deadband"])
    select_r = rise(priority[:, 1] - priority[:, 0], g1["arm_selection_deadband"], g1["arm_selection_ramp"] + g1["arm_selection_deadband"])
    select = torch.stack((select_l, select_r), dim=1)
    scale = torch.tensor(HORIZON_SCALE, dtype=torch.float32).to(raw.device)[None, :, None, None]
    delta = (
        bounded
        * scale
        * gate[:, None, None, None]
        * feat["availability"][:, None, :, None]
        * select[:, None, :, None]
    )
    original = reference_points[..., :3]
    left = original[:, :, 1, :] + delta[:, :, 0, :]
    right = original[:, :, 2, :] + delta[:, :, 1, :]
    left = torch.where(select_l[:, None, None] > 0, left, original[:, :, 1, :])
    right = torch.where(select_r[:, None, None] > 0, right, original[:, :, 2, :])
    positions = torch.stack(
        (
            original[:, :, 0, :],
            left,
            right,
            original[:, :, 3, :],
            original[:, :, 4, :],
        ),
        dim=2,
    )
    out = torch.cat((positions, reference_points[..., 3:]), dim=-1)
    return torch.where(gate[:, None, None, None] > 0, out, reference_points)


def _retreat_positions(feat, cfg, reference_points):
    d1 = cfg["D1"]
    distance = feat["distance"]
    gate_distance = rise(distance, *d1["distance_gate_rise_m"]) * (
        1.0 - rise(distance, *d1["distance_gate_fall_m"])
    )
    gate_attack = 1.0 - feat["attack"].amax(dim=-1)
    gate = (
        feat["g_front"]
        * feat["g_settle"]
        * feat["g_near"]
        * feat["risk"]
        * gate_distance
        * gate_attack
    )
    u = feat["u_h"]
    tangent = torch.stack((-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])), dim=-1)
    lateral = torch.tanh(feat["e_star_h"][:, 1] / d1["lateral_softsign_width_m"])
    velocity = (
        -d1["radial_away_weight"] * feat["u_h3"]
        - d1["lateral_away_weight"] * lateral[:, None] * tangent
    )
    velocity = sat(velocity, 1.0)
    delta_h = velocity * d1["translation_norm_limit_m_at_100ms"] * gate[:, None]
    delta_p = torch.matmul(feat["r_hp"].transpose(-1, -2), delta_h.unsqueeze(-1)).squeeze(-1)
    scale = torch.tensor(HORIZON_SCALE, dtype=torch.float32).to(delta_p.device)[None, :, None, None]
    translate = delta_p[:, None, None, :] * scale
    positions = reference_points[..., :3] + translate
    out = torch.cat((positions, reference_points[..., 3:]), dim=-1)
    return torch.where(gate[:, None, None, None] > 0, out, reference_points)


def _combined_positions(feat, cfg, reference_points):
    g = _guarded_positions(feat, cfg, reference_points)
    d = _retreat_positions(feat, cfg, reference_points)
    # G already contains the only wrist changes; apply D's common translation
    # derived from the same original Y0.
    d_translate = d[..., :3] - reference_points[..., :3]
    positions = g[..., :3] + d_translate
    # Total wrist offset from original <= 25 mm + 12 mm.
    limit = (
        cfg["G1"]["wrist_offset_norm_limit_m"]
        + cfg["D1"]["translation_norm_limit_m_at_100ms"]
    )
    for hand in (1, 2):
        offset = positions[:, :, hand, :] - reference_points[:, :, hand, :3]
        bounded = sat(offset, limit)
        positions = torch.cat(
            (
                positions[:, :, :hand, :],
                bounded[:, :, None, :],
                positions[:, :, hand + 1 :, :],
            ),
            dim=2,
        )
    out = torch.cat((positions, reference_points[..., 3:]), dim=-1)
    g_gate = feat["g_front"] * feat["g_settle"] * feat["g_near"] * feat["risk"]
    d_distance = rise(feat["distance"], *cfg["D1"]["distance_gate_rise_m"]) * (
        1.0 - rise(feat["distance"], *cfg["D1"]["distance_gate_fall_m"])
    )
    d_gate = (
        g_gate
        * d_distance
        * (1.0 - feat["attack"].amax(dim=-1))
    )
    active = (g_gate > 0) | (d_gate > 0)
    return torch.where(active[:, None, None, None], out, reference_points)


class PatchModule(nn.Module):
    mode = "defense_patch"
    yaw = 0.0
    lateral = 0.0

    def __init__(self, cfg: dict, variant: str):
        super().__init__()
        if variant not in {"I0", "G1", "D1", "GD1"}:
            raise ValueError(variant)
        self.cfg = cfg
        self.variant = variant

    def forward(self, obs: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if self.variant == "I0":
            return reference
        feat = features(obs, reference, self.cfg)
        points = reference.reshape(1, 5, 5, 9)
        if self.variant == "G1":
            return _guarded_positions(feat, self.cfg, points).reshape(1, 225)
        if self.variant == "D1":
            return _retreat_positions(feat, self.cfg, points).reshape(1, 225)
        return _combined_positions(feat, self.cfg, points).reshape(1, 225)


def patch(obs: torch.Tensor, base_target_pose: torch.Tensor, cfg: dict, variant: str) -> torch.Tensor:
    return PatchModule(cfg, variant)(obs, base_target_pose)
