"""Replay a checked SKEL-H motion file as a single native-skeleton overlay."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from .model import ArticulatedSKEL, DOF_COUNT, DOF_NAMES
from .video_pipeline import MOTION_SCHEMA, digest, normalized_info


def load_motion(path):
    with np.load(path, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    meta = json.loads(data.pop("metadata_json").item())
    n = meta.get("source_frames", 0)
    expected = {"frame_index": (n,), "poses": (n, 46), "betas": (n, 10), "trans": (n, 3),
                "camera_k": (n, 4), "camera_t": (n, 3), "target_valid": (n,),
                "hand_valid": (n, 2), "q_hand": (n, 2, DOF_COUNT), "hand_reason": (n, 2),
                "hand_before_px": (n, 2), "hand_after_px": (n, 2)}
    if (meta.get("schema") != MOTION_SCHEMA or meta.get("fps") != 30 or n <= 0
            or meta.get("hand_dofs") != list(DOF_NAMES) or meta.get("hand_sides") != ["left", "right"]
            or set(data) != set(expected) or any(data[k].shape != v for k, v in expected.items())
            or not np.array_equal(data["frame_index"], np.arange(n))):
        raise ValueError("Incompatible SKEL-H motion schema or timeline")
    target, hands = data["target_valid"], data["hand_valid"]
    if (target.dtype != np.bool_ or hands.dtype != np.bool_ or hands[~target].any()
            or (data["q_hand"][~hands] != 0).any() or not np.array_equal(data["hand_reason"] == "ok", hands)):
        raise ValueError("Inconsistent target or hand mask")
    for key in ("poses", "betas", "trans", "camera_k", "camera_t", "q_hand"):
        if data[key].dtype != np.float32 or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid motion tensor: {key}")
    if np.any(data["camera_k"][target, :2] <= 0) or np.any(data["camera_t"][target, 2] <= 0):
        raise ValueError("Invalid articulated video camera")
    return meta, data


def model_for_motion(meta, assets, audit, device):
    gender = meta["gender"]
    if gender not in ("male", "female"):
        raise ValueError("Invalid SKEL-H asset gender")
    native = assets/"skel"/f"skel_{gender}.pkl"
    teacher = assets/"smplh"/f"SMPLH_{gender.upper()}.pkl"
    if (digest(native) != meta["skel_sha256"] or digest(teacher) != meta["smplh_sha256"]
            or digest(Path(__file__).with_name("model.py")) != meta["model_code_sha256"]):
        raise ValueError("Motion was built for a different model or version")
    return ArticulatedSKEL.from_audited_assets(
        gender=gender, skel_dir=native.parent, smplh_path=teacher, audit_path=audit,
    ).to(device).eval()


def iter_vertices(model, data, device, batch_size):
    for start in range(0, len(data["frame_index"]), batch_size):
        stop = min(start + batch_size, len(data["frame_index"]))
        ids = np.flatnonzero(data["target_valid"][start:stop]) + start
        vertices = {}
        if len(ids):
            def tensor(key):
                return torch.as_tensor(data[key][ids], device=device)
            with torch.no_grad():
                out = model(tensor("poses"), tensor("betas"), tensor("trans"), q_hand=tensor("q_hand"))
            vertices = dict(zip(ids, out.skel_verts.cpu().numpy()))
        for index in range(start, stop):
            yield vertices.get(index)


def render(meta, data, model, video, out, device, height, batch_size, frame_range=None):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import cv2
    import imageio.v2 as imageio
    import pyrender
    import trimesh

    cv2.setNumThreads(1)
    info = normalized_info(video)
    if ([info["width"], info["height"]] != meta["size"] or info["frames"] != meta["source_frames"]
            or info["fps"] != meta["fps"] or digest(video) != meta["source_sha256"]):
        raise ValueError("Input video does not match the motion archive")
    start, stop = frame_range or (0, info["frames"])
    if not 0 <= start < stop <= info["frames"]:
        raise ValueError("Invalid frame range")
    h = max(2, (min(info["height"], height) // 2) * 2)
    w = max(2, (round(info["width"] * h / info["height"]) // 2) * 2)
    focal_scale = np.tile(np.array([w, h]) / np.asarray(meta["size"]), 2)
    faces = model.body.skel_f.detach().cpu().numpy()
    rot180 = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    face_color = np.tile([236, 235, 228, 255], (len(faces), 1)).astype(np.uint8)
    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    temporary = out.with_name(out.stem + ".part.mp4")
    if out.exists() or temporary.exists():
        raise FileExistsError("Output or unverified partial video already exists")
    source = cv2.VideoCapture(str(video))
    try:
        if start and (not source.set(cv2.CAP_PROP_POS_FRAMES, start)
                      or round(source.get(cv2.CAP_PROP_POS_FRAMES)) != start):
            raise RuntimeError("Cannot seek to verified preview range")
        section = {key: value[start:stop] for key, value in data.items()}
        with imageio.get_writer(temporary, fps=30, codec="libx264", macro_block_size=1,
                                ffmpeg_params=["-threads", "2", "-pix_fmt", "yuv420p"]) as writer:
            for i, vertices in enumerate(iter_vertices(model, section, device, batch_size), start):
                ok, image = source.read()
                if not ok:
                    raise RuntimeError(f"Decoder stopped before frame {i}")
                frame = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
                if vertices is not None:
                    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, face_colors=face_color, process=False)
                    mesh.apply_transform(rot180)
                    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(.45, .45, .45))
                    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
                    fx, fy, cx, cy = data["camera_k"][i] * focal_scale
                    camera = pyrender.IntrinsicsCamera(fx, fy, cx, cy, zfar=1e12)
                    pose = np.eye(4)
                    # The model is flipped about X; the OpenGL camera pose is the inverse view.
                    pose[:3, 3] = data["camera_t"][i] * [-1, 1, 1]
                    scene.add(camera, pose=pose)
                    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.9), pose=pose)
                    rgba, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
                    alpha = rgba[..., 3:] / 255.
                    frame = (rgba[..., :3] * alpha + frame * (1 - alpha)).astype(np.uint8)
                writer.append_data(frame)
            if stop == info["frames"] and source.read()[0]:
                raise RuntimeError("Extra source frames after the motion archive ended")
    finally:
        source.release()
        renderer.delete()
    produced = normalized_info(temporary)
    if produced["frames"] != stop - start or produced["fps"] != meta["fps"]:
        raise RuntimeError("Output timeline does not match the motion archive")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(temporary), "-f", "null", "-"], check=True)
    temporary.rename(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--motion", required=True, type=Path)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--frame-range", type=int, nargs=2, metavar=("FIRST", "STOP"),
                    help="Render this half-open, zero-based preview interval")
    args = ap.parse_args(argv)
    if args.height < 2 or not 1 <= args.batch_size <= 16:
        ap.error("height must be >= 2 and batch size between 1 and 16")
    torch.set_num_threads(2)
    meta, data = load_motion(args.motion)
    model = model_for_motion(meta, args.assets, args.audit, args.device)
    render(meta, data, model, args.video, args.out, args.device, args.height, args.batch_size, args.frame_range)


if __name__ == "__main__":
    main()
