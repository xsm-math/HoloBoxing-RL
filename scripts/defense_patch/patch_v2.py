"""Independent v2 patch formulas (G2 wrist retraction assist, S2 pelvis side-step)."""
from __future__ import annotations

import torch
from torch import nn

from .features_v2 import (
    EPS,
    future_axes,
    points_and_gates,
    ramp,
    sat,
    unit,
)

HORIZON = (0.2, 0.4, 0.6, 0.8, 1.0)


def _g2(feat, cfg, points):
    g2 = cfg["G2"]
    latest, previous = feat["latest"], feat["previous"]
    u = feat["u"]
    u3 = torch.cat((u, torch.zeros_like(u[:, :1])), dim=-1)
    q_now = latest[:, 1:3, :3] - latest[:, 0:1, :3]
    q_prev = previous[:, 1:3, :3] - previous[:, 0:1, :3]
    v_now = ((q_now - q_prev) / cfg["common"]["control_dt_s"] * u3[:, None, :]).sum(-1)

    wrist = points[:, :, 1:3, :3]
    pelvis = points[:, :, 0:1, :3]
    rel_plan_h = torch.matmul(
        wrist - pelvis, feat["r_hp"].transpose(-1, -2)
    )
    segments = (rel_plan_h[:, 1:] - rel_plan_h[:, :-1]) / cfg["common"]["control_dt_s"]
    v_segments = (segments * u3[:, None, None, :]).sum(-1)  # (1,4,2)
    v_max = v_segments.amax(dim=1)
    retract = ramp(-v_now, *g2["current_retraction_speed_rise_m_s"]) * ramp(
        -v_max, *g2["planned_retraction_speed_rise_m_s"]
    )
    forward_any = (v_segments >= 0.0).any(dim=1)
    retract = torch.where(forward_any, torch.zeros_like(retract), retract)

    guard_local = torch.stack(
        (
            torch.full_like(u[:, 0], g2["guard_anchor_body_m"][0]),
            torch.full_like(u[:, 0], g2["guard_anchor_body_m"][1]),
            torch.full_like(u[:, 0], g2["guard_anchor_body_m"][2]),
        ),
        dim=-1,
    )[:, None, :].expand(-1, 2, -1)
    guard_local = torch.stack(
        (
            guard_local[:, :, 0],
            guard_local[:, :, 1] * torch.tensor([1.0, -1.0], dtype=torch.float32),
            guard_local[:, :, 2],
        ),
        dim=-1,
    )
    r_future = future_axes(points)
    guard_target = points[:, :, 0:1, :3] + torch.matmul(
        r_future.unsqueeze(2), guard_local[:, None, :, :, None]
    ).squeeze(-1)
    b = guard_target[:, 0] - wrist[:, 0]
    m = (wrist[:, 4] - points[:, 4, 0:1, :3]) - (wrist[:, 0] - points[:, 0, 0:1, :3])
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    nm = torch.linalg.vector_norm(m, dim=-1, keepdim=True)
    align = (unit(b) * unit(m)).sum(-1)
    align = torch.where(
        (nb.squeeze(-1) > cfg["common"]["epsilon"]) & (nm.squeeze(-1) > cfg["common"]["epsilon"]),
        align,
        torch.zeros_like(align),
    )
    priority = retract * ramp(align, *g2["return_alignment_cosine_rise"])
    select_l = ramp(priority[:, 0] - priority[:, 1], *g2["selection_difference_rise"])
    select_r = ramp(priority[:, 1] - priority[:, 0], *g2["selection_difference_rise"])
    select = torch.stack((select_l, select_r), dim=1)

    raw = guard_target - wrist
    bounded = sat(raw, g2["wrist_offset_limit_m_at_100ms"])
    horizon = torch.tensor(HORIZON, dtype=torch.float32).to(raw.device)[None, :, None, None]
    delta = (
        bounded
        * horizon
        * (feat["F"] * feat["risk"])[:, None, None, None]
        * priority[:, None, :, None]
        * select[:, None, :, None]
    )
    original = points[:, :, :, :3]
    left = original[:, :, 1, :] + delta[:, :, 0, :]
    right = original[:, :, 2, :] + delta[:, :, 1, :]
    left = torch.where(select_l[:, None, None] > 0, left, original[:, :, 1, :])
    right = torch.where(select_r[:, None, None] > 0, right, original[:, :, 2, :])
    positions = torch.stack(
        (original[:, :, 0, :], left, right, original[:, :, 3, :], original[:, :, 4, :]), dim=2
    )
    out = torch.cat((positions, points[..., 3:]), dim=-1)
    active = feat["valid"] & ((feat["F"] * feat["risk"]) > 0)
    return torch.where(active[:, None, None, None], out, points)


def _s2(feat, cfg, points):
    s2 = cfg["S2"]
    arms = feat["opponent"][:, 1:3]  # (1,2,3) opponent wrists in P
    centers = torch.tensor(
        cfg["common"]["threat_centers_P_m"], dtype=torch.float32
    ).to(points.device)[None, None, :, :]
    diff = centers - arms[:, :, None, :]  # (1,2,2,3)
    b_h = torch.matmul(diff, feat["r_hp"].transpose(-1, -2))  # (1,2,2,3)
    along = (b_h * feat["tangent"][:, None, None, :]).sum(-1)  # (1,2,2)
    weight = feat["rho"].square()
    moment = (weight * along).sum((-1, -2)) / (weight.sum((-1, -2)) + cfg["common"]["epsilon"])
    h_up = points.new_tensor([0.0, 0.0, 1.0])
    upright = ramp((feat["self_z"] * h_up).sum(-1), *s2["upright_z_cosine_rise"])
    alpha = (
        feat["F"]
        * feat["risk"]
        * upright
        * torch.tanh(moment / s2["lateral_moment_softness_m"])
    )
    direction_p = torch.matmul(
        feat["r_hp"].transpose(-1, -2), feat["tangent"].unsqueeze(-1)
    ).squeeze(-1)
    horizon = torch.tensor(HORIZON, dtype=torch.float32).to(points.device)[None, :, None]
    displacement = (
        horizon
        * s2["pelvis_offset_limit_m_at_100ms"]
        * alpha[:, None, None]
        * direction_p[:, None, :]
    )
    pelvis = points[:, :, 0, :3]
    increases = []
    for point in (1, 2, 3, 4):
        vector = points[:, :, point, :3] - pelvis
        l0 = torch.linalg.vector_norm(vector, dim=-1)
        l1 = torch.linalg.vector_norm(vector - displacement, dim=-1)
        increases.append(l1 - l0)
    increase = torch.stack(increases, dim=-1).amax()
    beta = (s2["max_point_to_pelvis_length_increase_m"] / increase.clamp_min(EPS)).clamp(max=1.0)
    displacement = beta * displacement
    positions = torch.stack(
        (
            pelvis + displacement,
            points[:, :, 1, :3],
            points[:, :, 2, :3],
            points[:, :, 3, :3],
            points[:, :, 4, :3],
        ),
        dim=2,
    )
    out = torch.cat((positions, points[..., 3:]), dim=-1)
    active = feat["valid"] & ((feat["F"] * feat["risk"] * upright) > 0)
    return torch.where(active[:, None, None, None], out, points)


class PatchV2(nn.Module):
    mode = "defense_patch_v2"
    yaw = 0.0
    lateral = 0.0

    def __init__(self, cfg, variant):
        super().__init__()
        if variant not in {"I0", "G2", "S2"}:
            raise ValueError(variant)
        self.cfg = cfg
        self.variant = variant

    def forward(self, obs, reference):
        if self.variant == "I0":
            return reference
        points = reference.reshape(1, 5, 5, 9)
        feat = points_and_gates(obs, reference, self.cfg)
        if self.variant == "G2":
            return _g2(feat, self.cfg, points).reshape(1, 225)
        return _s2(feat, self.cfg, points).reshape(1, 225)


def patch_v2(obs, base_target_pose, cfg, variant):
    return PatchV2(cfg, variant)(obs, base_target_pose)
