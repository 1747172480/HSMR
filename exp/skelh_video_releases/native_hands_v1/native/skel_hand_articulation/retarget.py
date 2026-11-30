"""Retarget canonical HaMeR local rotations without its wrist, camera or mesh."""

import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .model import DOF_COUNT, MANIFEST, PARENTS, dense, hand_basis, hash_file


REFLECTION = np.diag([-1., 1., 1.])
AXES_AND_SIGNS = tuple(
    tuple(("xyz".index(dof.axis[-1]), dof.axis_sign) for dof in joint.dofs)
    for joint in MANIFEST.templates
)
ORTHTOL = .025
DEFAULT_RESIDUAL_RAD = .60
LEGACY_FORMAT = "HaMeR-MANO-V6-phase3"


@dataclass
class Retargeted:
    angles: np.ndarray
    valid: np.ndarray
    reason: np.ndarray
    max_residual_rad: np.ndarray

    def summary(self):
        return {
            "frames": len(self.valid),
            "valid_left": int(self.valid[:, 0].sum()),
            "valid_right": int(self.valid[:, 1].sum()),
            "valid_both": int(self.valid.all(axis=1).sum()),
            "reason_left": counts(self.reason[:, 0]),
            "reason_right": counts(self.reason[:, 1]),
        }


def counts(values):
    unique, frequency = np.unique(values, return_counts=True)
    return dict(zip(unique.tolist(), frequency.tolist()))


def load_mano_bases(mano_path, audit_path):
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    row = next((a for a in audit["assets"] if a["id"] == "mano_right_official"), None)
    if not row or row["status"] != "PASS_ASSET" or hash_file(mano_path) != row["sha256"]:
        raise ValueError("MANO_RIGHT must match the licensed asset's audited SHA-256")
    with Path(mano_path).open("rb") as stream:
        mano = pickle.load(stream, encoding="latin1")
    template = np.asarray(mano["v_template"], dtype=np.float64)
    regressor = dense(mano["J_regressor"])
    tree = np.asarray(mano["kintree_table"])
    parents = np.array([0 if p is None else p + 1 for p in PARENTS])
    if (template.shape != (778, 3) or regressor.shape != (16, 778) or tree.shape != (2, 16)
            or not np.array_equal(tree[1], np.arange(16)) or not np.array_equal(tree[0, 1:], parents)):
        raise ValueError("Unexpected MANO joint order or neutral template")
    right = regressor @ template
    if not np.isfinite(right).all():
        raise ValueError("Non-finite MANO neutral joints")
    hands = torch.from_numpy(np.stack((right @ REFLECTION, right)))[None]
    return hand_basis(hands[:, :, 1:], hands[:, :, 0])[0].numpy()


def retarget_rotations(hand_pose, side_valid, source_basis, target_lateral_signs, *,
                       max_residual_rad=DEFAULT_RESIDUAL_RAD):
    """Convert (N, 2, 15, 3, 3) raw rotations; invalid sides produce exactly zero angles."""
    raw = np.asarray(hand_pose)
    valid = np.asarray(side_valid, dtype=bool).copy()
    source_basis = np.asarray(source_basis, dtype=np.float64)
    target_lateral_signs = np.asarray(target_lateral_signs)
    if raw.ndim != 5 or raw.shape[1:] != (2, 15, 3, 3) or valid.shape != raw.shape[:2]:
        raise ValueError("Wrong shape of cached local rotations or validity mask")
    if (source_basis.shape != (2, 15, 3, 3) or not np.isfinite(source_basis).all()
            or not np.allclose(source_basis.swapaxes(-1, -2) @ source_basis, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(source_basis), 1, atol=1e-5)):
        raise ValueError("Invalid source anatomical bases")
    if (target_lateral_signs.shape != (2,) or not np.isin(target_lateral_signs, [-1, 1]).all()
            or not np.isfinite(max_residual_rad) or not 0 < max_residual_rad < np.pi):
        raise ValueError("Invalid target signs or rotation error threshold")
    angles = np.zeros(raw.shape[:2] + (DOF_COUNT,), dtype=np.float32)
    reason = np.full(raw.shape[:2], "source_invalid", dtype="<U32")
    residual = np.full(raw.shape[:2], np.nan, dtype=np.float32)
    for side in range(2):
        ids = np.flatnonzero(valid[:, side])
        f = raw[ids, side].astype(np.float64)
        finite = np.isfinite(f).all(axis=(1, 2, 3))
        reason[ids[~finite], side] = "rotation_nonfinite"
        f, ids = f[finite], ids[finite]
        if not len(ids):
            continue
        norm = np.max(np.abs(f.swapaxes(-1, -2) @ f - np.eye(3)), axis=(1, 2, 3))
        proper = (norm <= ORTHTOL) & (np.min(np.linalg.det(f), axis=1) > 0)
        reason[ids[~proper], side] = "rotation_invalid"
        f, ids = f[proper], ids[proper]
        if not len(ids):
            continue
        u, _, vh = np.linalg.svd(f)
        f = u @ vh
        if side == 0:
            f = REFLECTION @ f @ REFLECTION
        basis = source_basis[side]
        local = basis.swapaxes(-1, -2) @ f @ basis
        result = np.zeros((len(ids), DOF_COUNT), dtype=np.float64)
        errors = np.zeros((len(ids), 15), dtype=np.float64)
        cursor = 0
        for joint, controls in enumerate(AXES_AND_SIGNS):
            mat = local[:, joint]
            rot = Rotation.from_matrix(mat)
            if len(controls) == 1:
                euler = np.zeros((len(ids), 3))
                euler[:, 0] = np.arctan2(mat[:, 2, 1] - mat[:, 1, 2], mat[:, 1, 1] + mat[:, 2, 2])
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Gimbal lock detected")
                    euler = rot.as_euler("XYZ")
            projected = np.zeros_like(euler)
            for axis, sign in controls:
                projected[:, axis] = euler[:, axis]
                parity = 1 if axis == 0 else target_lateral_signs[side]
                result[:, cursor] = projected[:, axis] * sign * parity
                cursor += 1
            errors[:, joint] = (Rotation.from_euler("XYZ", projected).inv() * rot).magnitude()
        maxima = errors.max(axis=1)
        residual[ids, side] = maxima
        good = maxima <= max_residual_rad
        reason[ids[~good], side] = "unsupported_axes"
        reason[ids[good], side] = "ok"
        angles[ids[good], side] = result[good]
    return Retargeted(angles, reason == "ok", reason, residual)


def recorded_arg(command, name):
    if not isinstance(command, list) or command.count(name) != 1:
        raise ValueError(f"HaMeR completion command needs exactly one {name}")
    index = command.index(name) + 1
    if index >= len(command) or not isinstance(command[index], str) or command[index].startswith("--"):
        raise ValueError(f"HaMeR completion command has no value for {name}")
    return command[index]


def verify_provenance(npz_path, video_path, manifest_path, done_path, frames, fps):
    """Check the existing run manifest and the independently completed HaMeR step."""
    npz_path, video_path = Path(npz_path).resolve(), Path(video_path).resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    done = json.loads(Path(done_path).read_text(encoding="utf-8"))
    if (Path(manifest.get("source", "")).resolve() != video_path or manifest.get("frames") != frames
            or manifest.get("fps") != fps or manifest.get("normalized_sha256") != hash_file(video_path)):
        raise ValueError("Video does not match the run manifest's source, SHA-256 or timeline")
    command = done.get("command")
    if (Path(recorded_arg(command, "--video")).resolve() != video_path
            or Path(recorded_arg(command, "--out")).resolve() != npz_path
            or float(recorded_arg(command, "--fps")) != fps
            or done.get("validation", {}).get("frames") != frames):
        raise ValueError("HaMeR completion record does not match the video, output or timeline")
    matches = [v for k, v in done.get("outputs", {}).items() if Path(k).resolve() == npz_path]
    if (len(matches) != 1 or matches[0].get("bytes") != npz_path.stat().st_size
            or matches[0].get("sha256") != hash_file(npz_path)):
        raise ValueError("HaMeR cache does not match the completed step's SHA-256")
    return npz_path, video_path


def load_verified_hamer(npz_path, video_path, manifest_path, done_path, target_valid, fps,
                        image_size, source_basis, target_lateral_signs, *, min_confidence):
    target_valid = np.asarray(target_valid)
    if (target_valid.ndim != 1 or target_valid.dtype != np.bool_ or not len(target_valid)
            or not np.isfinite(fps) or fps <= 0 or not np.isfinite(min_confidence)
            or not 0 <= min_confidence <= 1):
        raise ValueError("Invalid timeline, target mask or confidence threshold")
    frames = target_valid.size
    path, video = verify_provenance(npz_path, video_path, manifest_path, done_path, frames, fps)
    with np.load(path, allow_pickle=False) as z:
        required = {"format_version", "source_video", "fps", "width", "height", "is_right",
                    "hand_pose", "valid", "raw_valid", "interpolated", "processed", "confidence"}
        if missing := required - set(z.files):
            raise ValueError(f"HaMeR cache is missing {sorted(missing)}")
        if (z["format_version"].item() != LEGACY_FORMAT or Path(z["source_video"].item()).resolve() != video
                or not np.array_equal(z["is_right"], [0, 1])):
            raise ValueError("Unsupported HaMeR format, source path or left/right order")
        if (z["fps"].item() != fps or tuple(image_size) != (z["width"].item(), z["height"].item())):
            raise ValueError("HaMeR FPS or image size does not match the source")
        if "frame_index" in z and not np.array_equal(z["frame_index"], np.arange(frames)):
            raise ValueError("HaMeR frame indices are not sequential and aligned")
        masks = [z[key] for key in ("valid", "raw_valid", "interpolated", "processed")]
        confidence = z["confidence"]
        hand_pose = z["hand_pose"]
    if (any(a.shape != (frames, 2) or a.dtype != np.bool_ for a in masks)
            or confidence.shape != (frames, 2) or hand_pose.shape != (frames, 2, 15, 3, 3)
            or hand_pose.dtype.kind != "f" or confidence.dtype.kind != "f"):
        raise ValueError("HaMeR arrays do not match the verified frame count or format")
    valid, raw, interpolated, processed = masks
    confidence_ok = np.isfinite(confidence) & (confidence >= min_confidence)
    use = target_valid[:, None] & processed & valid & raw & ~interpolated & confidence_ok
    result = retarget_rotations(hand_pose, use, source_basis, target_lateral_signs)
    # Report why each hand falls back without overriding a genuine conversion rejection.
    source_ok = valid & raw
    result.reason[source_ok & ~confidence_ok] = "low_confidence"
    result.reason[~source_ok] = "source_invalid"
    result.reason[~processed] = "not_processed"
    result.reason[interpolated] = "interpolated"
    result.reason[~target_valid] = "target_missing"
    return result
