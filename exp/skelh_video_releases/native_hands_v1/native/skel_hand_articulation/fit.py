"""Fit native finger controls using WholeBody tracks and optional local 3-D evidence."""

from dataclasses import dataclass

import torch

from .model import DOF_COUNT, DOF_NAMES, finger_keypoints

TIPS = (4, 8, 12, 16, 20)
ARTICULATED_POINTS = tuple(i for i in range(21) if i not in (0, 1, 5, 9, 13, 17))


@dataclass
class HandFit:
    angles: torch.Tensor
    valid: torch.Tensor
    eligible: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    wrist_error: torch.Tensor
    reason: list


def project(points, k, t):
    view = points + t[:, None, None]
    return view[..., :2] / view[..., 2:].clamp_min(.01) * k[:, None, None, :2] + k[:, None, None, 2:]


def palm_local(points):
    root = points[..., 0, :]
    forward = points[..., 9, :] - root
    scale = torch.linalg.vector_norm(forward, dim=-1)
    z = torch.nn.functional.normalize(forward, dim=-1, eps=1e-6)
    lateral = points[..., 5, :] - points[..., 17, :]
    y = torch.nn.functional.normalize(torch.linalg.cross(z, lateral, dim=-1), dim=-1, eps=1e-6)
    x = torch.linalg.cross(y, z, dim=-1)
    basis = torch.stack((x, y, z), dim=-1)
    return ((points - root.unsqueeze(-2)) @ basis) / scale.clamp_min(1e-6)[..., None, None]


def angle_bounds(reference):
    lower, upper = [], []
    for name in DOF_NAMES:
        if "flexion_extension" in name:
            lower.append(-.35 if "mcp" in name or "cmc" in name else -.18)
            upper.append(1.68 if "thumb" not in name else 1.35)
        else:
            lower.append(-.80 if "thumb" in name else -.53)
            upper.append(.84 if "thumb" in name else .53)
    return reference.new_tensor(lower), reference.new_tensor(upper)


def measurement(points, projected, weights, scale):
    # Compare shape around the seen wrist without allowing the fitted model to move the wrist.
    model = projected - projected[..., :1, :]
    observed = points - points[..., :1, :]
    diff = (model - observed) / scale[..., None, None]
    squared = diff.square().sum(-1)
    rms = ((squared * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)).sqrt()
    return diff, rms


def setup_measurements(points, scores, neutral_uv, target_valid):
    seen = torch.isfinite(points).all(-1) & torch.isfinite(scores) & (scores >= .40)
    clean = points.nan_to_num(posinf=0, neginf=0)
    # Whose hand and where: compare its wrist to the unmodified native wrist projection.
    scale = torch.linalg.vector_norm(clean[..., 9, :] - clean[..., 0, :], dim=-1)
    wrist_error = torch.linalg.vector_norm(clean[..., 0, :] - neutral_uv[..., 0, :], dim=-1)
    optical = (seen[..., 0] & seen[..., 9] & (seen.sum(-1) >= 14)
               & (seen[..., TIPS].sum(-1) >= 3) & (scale >= 10))
    wrist_matches = wrist_error <= .75 * scale + 2
    # Independently reject a likely exchanged left/right association when both wrists are seen.
    other_wrist = torch.linalg.vector_norm(clean[..., 0, :] - neutral_uv.flip(1)[..., 0, :], dim=-1)
    wrist_matches &= (other_wrist + .20 * scale >= wrist_error) | ~seen.flip(1)[..., 0]
    eligible = target_valid[:, None] & optical & wrist_matches
    weights = torch.where(seen, scores.nan_to_num().clamp(0, 1).square(), torch.zeros_like(scores))
    weights[..., [0, 1, 5, 9, 13, 17]] = 0
    return clean, weights, scale.clamp_min(10), wrist_error, optical, wrist_matches, eligible


def fit_hands(frame, intrinsics, translation, points, scores, target_valid, initial, *,
              source3d=None, source3d_valid=None, steps=36):
    if points.shape[-3:] != (2, 21, 2) or scores.shape != points.shape[:-1] or steps <= 0:
        raise ValueError("Expected aligned left/right WholeBody points and confidence")
    if initial.shape != (*points.shape[:2], DOF_COUNT):
        raise ValueError("Hand angles do not match the video timeline")
    frame = tuple(arr.detach() for arr in frame)
    if (source3d is None) != (source3d_valid is None):
        raise ValueError("3-D evidence requires a matching validity mask")
    lower, upper = angle_bounds(initial)
    neutral = torch.zeros_like(initial)
    with torch.no_grad():
        neutral_uv = project(finger_keypoints(neutral, *frame), intrinsics, translation)
        obs, weight, scale, wrist_error, optical, wrist_match, eligible = setup_measurements(
            points, scores, neutral_uv, target_valid,
        )
        init = initial.nan_to_num().clamp(lower, upper)
        start_uv = project(finger_keypoints(init, *frame), intrinsics, translation)
        _, previous = measurement(obs, start_uv, weight, scale)
        relative3d = None if source3d is None else palm_local(source3d.nan_to_num(posinf=0, neginf=0))
        if source3d is not None:
            source3d_valid = source3d_valid & torch.isfinite(source3d).all(dim=(-1, -2))

    if eligible.any():
        def score(q):
            pose = finger_keypoints(q, *frame)
            uv = project(pose, intrinsics, translation)
            diff, _ = measurement(obs, uv, weight, scale)
            pixel = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.12,
                                                        reduction="none").sum(-1)
            objective = (pixel * weight).sum(-1) / weight.sum(-1).clamp_min(1e-6)
            objective = objective + .007 * (q - init).square().mean(-1)
            if relative3d is not None:
                delta = palm_local(pose)[..., ARTICULATED_POINTS, :] - relative3d[..., ARTICULATED_POINTS, :]
                prior = torch.nn.functional.smooth_l1_loss(delta, torch.zeros_like(delta),
                                                            beta=.20, reduction="none").mean(dim=(-1, -2))
                objective = objective + .22 * prior * source3d_valid
            return objective

        with torch.enable_grad():
            candidates = [init]
            # At a nearly planar hand an open pose can start on the wrong depth branch.
            curled = init.clone()
            for i, name in enumerate(DOF_NAMES):
                if name.endswith("flexion_extension") and not name.startswith("thumb"):
                    joint = name.split(".")[0].split("_")[-1]
                    curled[..., i] = init[..., i].clamp_min({"mcp": .38, "pip": .55, "dip": .22}[joint])
            best, best_loss = init, score(init).detach()
            for start in (*candidates, curled):
                q = start.detach().clone().requires_grad_(True)
                solver = torch.optim.Adam([q], lr=.065)
                for _ in range(steps):
                    solver.zero_grad()
                    (score(q) * eligible).sum().backward()
                    solver.step()
                    with torch.no_grad():
                        q.clamp_(lower, upper)
                with torch.no_grad():
                    loss = score(q)
                    better = loss < best_loss
                    best = torch.where(better[..., None], q, best)
                    best_loss = torch.minimum(loss, best_loss)
            q = best
    else:
        q = init
    with torch.no_grad():
        uv = project(finger_keypoints(q, *frame), intrinsics, translation)
        _, observed = measurement(obs, uv, weight, scale)
        improved = observed <= previous
        final = torch.where(improved[..., None], q, init)
        error = torch.minimum(observed, previous)
        accepted = eligible & torch.isfinite(error) & (error <= .28)
        final = torch.where(accepted[..., None], final, neutral)
        reasons = [["fit_error" for _ in range(2)] for _ in range(len(final))]
        def collect(mask, reason):
            for i, s in mask.nonzero().tolist():
                reasons[i][s] = reason
        collect(accepted, "ok")
        collect(~optical, "poor_observation")
        collect(optical & ~wrist_match, "wrist_mismatch")
        collect((~target_valid)[:, None].expand_as(accepted), "target_missing")
        nan = float("nan")
        before = torch.where(eligible, previous * scale, nan)
        after = torch.where(accepted, error * scale, nan)
        return HandFit(final, accepted, eligible, before, after, wrist_error, reasons)


def temporal_candidates(angles, valid, epoch):
    """Propose centered smoothing only inside a continuously verified hand track."""
    result = angles.clone()
    same_epoch = (epoch[2:] == epoch[1:-1]) & (epoch[:-2] == epoch[1:-1])
    use = valid[2:] & valid[1:-1] & valid[:-2] & same_epoch[:, None]
    averaged = .2 * angles[:-2] + .6 * angles[1:-1] + .2 * angles[2:]
    result[1:-1] = torch.where(use[..., None], averaged, angles[1:-1])
    return result
