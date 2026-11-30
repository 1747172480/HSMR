"""Produce reconstructable SKEL-H parameters from source-verified observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fit import fit_hands, measurement, project, setup_measurements, temporal_candidates
from .model import ArticulatedSKEL, DOF_COUNT, DOF_NAMES, finger_keypoints
from .retarget import load_mano_bases, load_verified_hamer
from .video_pipeline import MOTION_SCHEMA, digest, read_json, stamp, write_json

WB_HAND = np.array([range(91, 112), range(112, 133)])


def verified_stage_output(run, stage, path):
    record = read_json(run / "state" / f"{stage}_DONE.json")
    if record.get("outputs", {}).get(str(path)) != stamp(path):
        raise ValueError(f"Unverified {stage} output: {path}")


def frame_cameras(rows, target, image_size):
    n = len(rows)
    body = np.zeros((n, 46), np.float32)
    betas = np.zeros((n, 10), np.float32)
    intrinsics = np.zeros((n, 4), np.float32)
    camera_t = np.zeros((n, 3), np.float32)
    for i in np.flatnonzero(target):
        row = rows[i]
        pose = np.asarray(row["poses"])
        shape = np.asarray(row["betas"])
        cam = np.asarray(row["cam_t"])
        box = np.asarray(row["bbx_cs"])
        wh = np.asarray(row["wh"], dtype=np.float64)
        if (pose.shape != (1, 46) or shape.shape != (1, 10) or cam.shape != (1, 3)
                or box.shape != (1, 3) or wh.shape != (2,)
                or not all(np.isfinite(a).all() for a in (pose, shape, cam, box, wh))
                or min(*wh, cam[0, 2], box[0, 2]) <= 0):
            raise ValueError(f"Invalid HSMR geometry/camera at frame {i}")
        body[i], betas[i] = pose[0], shape[0]
        intrinsics[i] = np.r_[5000., 5000., wh / 2] * np.tile(np.asarray(image_size) / wh, 2)
        depth = cam[0, 2] * 256 / box[0, 2]
        camera_t[i] = np.r_[cam[0, :2] + (box[0, :2] - wh / 2) * depth / 5000, depth]
    return body, betas, intrinsics, camera_t


def baseline_for_guard(run, assets, audit, mano_right, device, gender, original, result, digest_source):
    marker = run / "state/04_motion_DONE.json"
    if marker.exists():
        from .render_video import load_motion
        path = run / "output/skel_h_motion.npz"
        verified_stage_output(run, "04_motion", path)
        meta, baseline = load_motion(path)
        if (meta["source_sha256"] != digest_source or meta["gender"] != gender
                or meta["model_code_sha256"] != digest(Path(__file__).with_name("model.py"))
                or meta["skel_sha256"] != digest(assets/"skel"/f"skel_{gender}.pkl")
                or meta["smplh_sha256"] != digest(assets/"smplh"/f"SMPLH_{gender.upper()}.pkl")
                or "wrist_alignment" in meta):
            raise ValueError("Cannot use an unrelated or already corrected baseline")
    else:
        baseline, _ = build_motion(run, assets, audit, mano_right, device, gender=gender)
    if not np.array_equal(baseline["poses"], original) or any(
        not np.array_equal(baseline[key], result[key])
        for key in ("betas", "trans", "camera_k", "camera_t", "target_valid", "frame_index")
    ):
        raise ValueError("Baseline does not match the unmodified body, camera and target timeline")
    return baseline


def build_motion(run, assets, audit, mano_right, device, *, gender="male", align_wrist=False):
    from baduanjin_tracking.io import load_targets

    run = run.resolve()
    manifest_path, done_path = run / "state/manifest.json", run / "state/03_hamer_DONE.json"
    manifest = read_json(manifest_path)
    source, n, fps = Path(manifest["source"]), manifest["frames"], manifest["fps"]
    if fps != 30 or digest(source) != manifest["normalized_sha256"]:
        raise ValueError("Run source or timeline does not match the manifest")
    cache = run / "cache"
    for stage, name in (("01_hsmr", "hsmr_30fps.npy"), ("01_hsmr", "targets_30fps.npz"),
                        ("02_wholebody", "wholebody_30fps.npz"), ("03_hamer", "hamer_30fps.npz")):
        verified_stage_output(run, stage, cache / name)
    tracking = load_targets(cache / "targets_30fps.npz", source_sha256=manifest["normalized_sha256"], fps=fps)
    target = tracking["valid"]
    rows = np.load(cache / "hsmr_30fps.npy", allow_pickle=True)
    if (target.shape != (n,) or len(rows) != n or not np.array_equal(target,
            np.array([bool(len(row["poses"])) for row in rows]))):
        raise ValueError("Pose data does not match verified target tracks")
    with np.load(cache / "wholebody_30fps.npz", allow_pickle=False) as z:
        if (z["source_sha256"].item() != manifest["normalized_sha256"] or z["fps"].item() != fps
                or not np.array_equal(z["target_id"], tracking["target_id"])
                or not np.array_equal(z["target_valid"], target)):
            raise ValueError("WholeBody source or identity does not match")
        size = (int(z["width"].item()), int(z["height"].item()))
        wb_points, wb_scores = z["keypoints"], z["scores"]
        points, scores = wb_points[:, WB_HAND], wb_scores[:, WB_HAND]
    if "width" in manifest and size != (manifest["width"], manifest["height"]):
        raise ValueError("WholeBody source dimensions do not match the run")
    with np.load(cache / "hamer_30fps.npz", allow_pickle=False) as z:
        if Path(z["wholebody_npz"].item()).resolve() != cache / "wholebody_30fps.npz":
            raise ValueError("HaMeR uses a different WholeBody cache")
        local3d = z["joints3d"].astype(np.float32)
        usable3d = z["raw_valid"] & z["valid"] & ~z["interpolated"] & (z["confidence"] >= .40) & target[:, None]
    model = ArticulatedSKEL.from_audited_assets(
        gender=gender, skel_dir=assets/"skel", smplh_path=assets/"smplh"/f"SMPLH_{gender.upper()}.pkl",
        audit_path=audit,
    ).to(device).eval()
    source_basis = load_mano_bases(mano_right, audit)
    direct = load_verified_hamer(cache/"hamer_30fps.npz", source, manifest_path, done_path, target, fps, size,
                                 source_basis, model.neutral_lateral_signs.cpu().numpy(), min_confidence=.40)
    body, betas, k, camera_t = frame_cameras(rows, target, size)
    positions = np.flatnonzero(target)
    result = {
        "frame_index": np.arange(n, dtype=np.int64), "poses": body, "betas": betas,
        "trans": np.zeros((n, 3), np.float32), "camera_k": k, "camera_t": camera_t,
        "target_valid": target, "q_hand": np.zeros((n, 2, DOF_COUNT), np.float32),
        "hand_valid": np.zeros((n, 2), bool), "hand_reason": np.full((n, 2), "target_missing", dtype="<U32"),
        "hand_before_px": np.full((n, 2), np.nan, np.float32),
        "hand_after_px": np.full((n, 2), np.nan, np.float32),
    }

    def tensor(values):
        return torch.as_tensor(values, device=device)

    if align_wrist:
        from skel.kin_skel import pose_param_names
        from .wrist_alignment import align_wrists, arm_indices, native_anchors, preserve_mask, restore_sides
        original = body.copy()
        arm_cols = arm_indices(pose_param_names)
        wrist_before = np.full((n, 2), np.nan, dtype=np.float32)
        wrist_after = wrist_before.copy()
        for start in range(0, len(positions), 12):
            ids = positions[start:start + 12]
            fixed = tuple(tensor(x[ids]) for x in (betas, result["trans"], k, camera_t))
            evaluate = lambda pose: native_anchors(model.body, pose, *fixed)
            aligned, _, before, after = align_wrists(
                tensor(body[ids]), arm_cols, evaluate, tensor(wb_points[ids]).float(),
                tensor(wb_scores[ids]).float(), tensor(target[ids]))
            body[ids] = aligned.cpu().numpy()
            wrist_before[ids], wrist_after[ids] = before.cpu().numpy(), after.cpu().numpy()

    def geometry(ids, poses=None):
        with torch.no_grad():
            out = model.body(poses=tensor((body if poses is None else poses)[ids]), betas=tensor(betas[ids]),
                             trans=tensor(result["trans"][ids]), skelmesh=False)
            return model.hand_frame(out)

    for batch in np.array_split(positions, max(1, (len(positions) + 23) // 24)):
        if not len(batch):
            continue
        fit = fit_hands(
            geometry(batch), tensor(k[batch]), tensor(camera_t[batch]), tensor(points[batch]).float(),
            tensor(scores[batch]).float(), tensor(target[batch]), tensor(direct.angles[batch]),
            source3d=tensor(local3d[batch]), source3d_valid=tensor(usable3d[batch]),
        )
        for key, value in (("q_hand", fit.angles), ("hand_valid", fit.valid),
                           ("hand_before_px", fit.before), ("hand_after_px", fit.after)):
            result[key][batch] = value.cpu().numpy()
        result["hand_reason"][batch] = fit.reason
    epoch = tracking["identity_epoch"]
    candidate = temporal_candidates(tensor(result["q_hand"]), tensor(result["hand_valid"]), tensor(epoch)).cpu().numpy()
    changed = np.flatnonzero(np.any(candidate != result["q_hand"], axis=(1, 2)))
    for ids in np.array_split(changed, max(1, (len(changed) + 23) // 24)):
        if not len(ids):
            continue
        with torch.no_grad():
            uv = project(finger_keypoints(tensor(candidate[ids]), *geometry(ids)), tensor(k[ids]), tensor(camera_t[ids]))
            obs, weights, scale, *_ = setup_measurements(tensor(points[ids]), tensor(scores[ids]), uv, tensor(target[ids]))
            _, err = measurement(obs, uv, weights, scale)
            pixels = (err * scale).cpu().numpy()
        smooth = result["hand_valid"][ids] & (err.cpu().numpy() <= .28) & (pixels <= result["hand_after_px"][ids] + .5)
        result["q_hand"][ids] = np.where(smooth[..., None], candidate[ids], result["q_hand"][ids])
        result["hand_after_px"][ids] = np.where(smooth, pixels, result["hand_after_px"][ids])
    if align_wrist:
        from .fit import TIPS
        baseline = baseline_for_guard(run, assets, audit, mano_right, device, gender, original, result,
                                      manifest["normalized_sha256"])
        restore = np.zeros((n, 2), dtype=bool)
        for start in range(0, len(positions), 16):
            ids = positions[start:start + 16]
            actual = points[ids][:, :, TIPS, :]
            seen = (scores[ids][:, :, TIPS] >= .40) & np.isfinite(actual).all(-1)
            count = seen.sum(-1)
            errors = []
            with torch.no_grad():
                for d in (baseline, result):
                    uv = project(finger_keypoints(tensor(d["q_hand"][ids]), *geometry(ids, d["poses"])),
                                 tensor(k[ids]), tensor(camera_t[ids])).cpu().numpy()
                    distances = np.linalg.norm(uv[:, :, TIPS] - actual, axis=-1)
                    errors.append(np.where(seen, distances, 0).sum(-1) / np.maximum(count, 1))
            restore[ids] = preserve_mask(baseline["hand_valid"][ids], result["hand_valid"][ids], *errors, count)
        protected = int((baseline["hand_valid"] & ~result["hand_valid"]).sum())
        rolled_back = int((restore & (wrist_before > wrist_after)).sum())
        restore_sides(result, baseline, restore, arm_cols)
        wrist_after[restore] = wrist_before[restore]
    valid = result["hand_valid"]
    accepted = result["hand_after_px"][valid]
    motion_meta = {
        "schema": MOTION_SCHEMA, "gender": gender, "source_sha256": manifest["normalized_sha256"],
        "source_frames": n, "fps": fps, "size": list(size), "hand_sides": ["left", "right"],
        "hand_dofs": list(DOF_NAMES), "hand_units": "radian", "camera": "opencv_pixels",
        "skel_sha256": digest(assets/"skel"/f"skel_{gender}.pkl"),
        "smplh_sha256": digest(assets/"smplh"/f"SMPLH_{gender.upper()}.pkl"),
        "model_code_sha256": digest(Path(__file__).with_name("model.py")),
    }
    if align_wrist:
        motion_meta["wrist_alignment"] = "native-arm-ik-guarded-v1"
    result["metadata_json"] = np.array(json.dumps(motion_meta, sort_keys=True))
    summary = {"target_frames": int(target.sum()), "direct": direct.summary(),
               "fit_left": int(valid[:, 0].sum()), "fit_right": int(valid[:, 1].sum()),
               "fit_both": int(valid.all(axis=1).sum()),
               "same_fit_hands_median_before_px": float(np.median(result["hand_before_px"][valid])) if len(accepted) else None,
               "same_fit_hands_median_after_px": float(np.median(accepted)) if len(accepted) else None}
    if align_wrist:
        measured = np.isfinite(wrist_before)
        changed = measured & (wrist_before > wrist_after)
        summary["wrist_alignment"] = {
            "measured_hands": int(measured.sum()), "adjusted_hands": int(changed.sum()),
            "protected_old_valid": protected, "rolled_back_arm_adjustments": rolled_back,
            "median_before_px": float(np.median(wrist_before[measured])) if measured.any() else None,
            "median_after_px": float(np.median(wrist_after[measured])) if measured.any() else None,
        }
    return result, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--mano-right", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--align-wrists", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(2)
    report = args.out.with_suffix(".json")
    if report.exists() or args.out.exists():
        ap.error("output already exists")
    data, summary = build_motion(args.run, args.assets, args.audit, args.mano_right, args.device,
                                 align_wrist=args.align_wrists)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **data)
    write_json(report, summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
