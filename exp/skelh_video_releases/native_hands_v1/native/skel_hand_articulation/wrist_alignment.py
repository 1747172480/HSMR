"""Fit a small native arm-pose correction. The wrist stays attached to the forearm."""

import torch
import numpy as np


def preserve_mask(baseline_valid, proposal_valid, error0, error1, tip_count):
    """Already accepted hands keep their baseline if absolute tip fit gets worse."""
    comparable = (tip_count >= 3) & np.isfinite(error0) & np.isfinite(error1)
    return baseline_valid & (~proposal_valid | ~comparable | (error1 > error0))


def restore_sides(result, baseline, restore, columns):
    for side, cols in enumerate(columns):
        rows = np.flatnonzero(restore[:, side])
        ix = np.ix_(rows, cols)
        result["poses"][ix] = baseline["poses"][ix]
    for key in ("q_hand", "hand_valid", "hand_reason", "hand_before_px", "hand_after_px"):
        result[key][restore] = baseline[key][restore]


def arm_indices(names):
    return [[names.index("shoulder_" + side + "_" + axis) for axis in "xyz"]
            + [names.index("elbow_flexion_" + side)] for side in ("l", "r")]


def native_anchors(body_model, poses, betas, trans, k, t):
    from skel.kin_skel import skel_joints_name
    from .fit import project

    ids = [[skel_joints_name.index(j + "_" + s) for j in ("hand", "ulna")] for s in ("l", "r")]
    out = body_model(poses=poses, betas=betas, trans=trans, skelmesh=False)
    joints = getattr(out, "joints_backup", out.joints)[:, ids]
    return project(joints, k, t), joints[..., 2]


@torch.no_grad()
def align_wrists(poses, indices, evaluate, points, scores, valid):
    """evaluate returns native wrist/elbow image coordinates and their depths for each side."""
    uv, depth = evaluate(poses)
    if not torch.isfinite(uv).all() or not torch.isfinite(depth).all():
        raise ValueError("Non-finite native arm projection")
    joints = [[91, 9, 7, 100], [112, 10, 8, 121]]
    xy, sc = points[:, joints], scores[:, joints]
    seen = torch.isfinite(xy).all(-1) & torch.isfinite(sc)
    root, body_wrist, elbow, mid = xy.nan_to_num().unbind(2)
    norm = lambda v: torch.linalg.vector_norm(v, dim=-1)
    palm = norm(root - mid)
    start = norm(root - uv[:, :, 0])
    side_ok = norm(root - uv.flip(1)[:, :, 0]) > start + 4
    observable = (seen.all(-1) & (sc[..., 0] >= .50) & (sc[..., 1:] >= .40).all(-1)
                  & (palm >= 10) & (norm(root - body_wrist) <= (.45 * palm + 2).clamp(max=14)))
    usable = (valid[:, None] & observable & side_ok & (start >= 2.5)
              & (start <= (2 * palm + 10).clamp(max=54)))
    corrected = poses.clone()
    best = start.clone()
    initial_body = norm(body_wrist - uv[:, :, 0])
    initial_elbow = norm(elbow - uv[:, :, 1])
    index = torch.as_tensor(indices, device=poses.device)
    if usable.any():
        # The two arms are independent branches. Perturb the same DOF on both
        # sides at once, then solve each small image-space IK system separately.
        cols = []
        for col in range(4):
            probe = poses.clone()
            probe[:, index[:, col]] += .002
            uv2, _ = evaluate(probe)
            cols.append(((uv2 - uv) / .002).flatten(2))
        jac = torch.stack(cols, dim=-1)
        # Keep the elbow near its original projection, rather than pulling it to
        # a noisier keypoint to make the wrist appear correct.
        jac[:, :, 2:] *= 1.8
        residual = torch.cat((root - uv[:, :, 0], torch.zeros_like(root)), -1)
        jt = jac.transpose(-1, -2)
        eye = torch.eye(4, device=poses.device, dtype=poses.dtype)
        dq = torch.linalg.solve(jt @ jac + (32.**2) * eye, (jt @ residual[..., None]))[..., 0]
        dq = dq * (.19 / norm(dq).clamp_min(.19))[..., None]
        dq = torch.where(usable[..., None], dq, 0.)
        for fraction in (1., .5, .25):
            trial = poses.clone()
            trial[:, index] += fraction * dq
            projected, z = evaluate(trial)
            wrist_uv, elbow_uv = projected.unbind(2)
            err = norm(wrist_uv - root)
            accept = (usable & (err < best) & (start - err >= 1.)
                      & (norm(body_wrist - wrist_uv) <= initial_body + .25)
                      & (norm(elbow_uv - uv[:, :, 1]) <= 4.)
                      & (norm(elbow_uv - elbow) <= initial_elbow + 1.5)
                      & ((z - depth).abs().amax(-1) <= .035))
            corrected[:, index] = torch.where(accept[..., None], trial[:, index], corrected[:, index])
            best = torch.where(accept, err, best)
    measured = valid[:, None] & observable
    return corrected, measured, torch.where(measured, start, float("nan")), torch.where(measured, best, float("nan"))
