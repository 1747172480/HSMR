"""Single-video entry point for the native articulated SKEL pipeline."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

FPS = 30
SCHEMA = "skel-h-video-run-v1"
MOTION_SCHEMA = "skel-h-motion-v1"
DATA = Path("/data/zyq/HSMR")
PROJECT = Path("/home/zyq/HSMR")
TRACK_CODE = Path("/home/zyq/bytetrack_runs/continuous_recovery_20261102_01/code")
PY_HSMR = Path("/data/zyq/venvs/hsmr_bytetrack_20261028/bin/python")
PY_WHOLEBODY = Path("/data/zyq/conda_envs/mmpose/bin/python")
PY_HAMER = Path("/data/zyq/venvs/hamer/bin/python")
RECOVERY_DEFAULT = DATA / "bytetrack_runs/SVID_20260924_151921_1_20261102_recovery_01/reference/recovery.json"
REID_SHA = "cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18"


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(obj, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def check_binaries():
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise RuntimeError(f"{name} is required")


def probe_media(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-of", "json", str(path),
    ], text=True))["streams"]
    if not streams:
        raise ValueError(f"No video track: {path}")
    return streams[0]


def normalized_info(path):
    info = probe_media(path)
    count = int(info.get("nb_frames", "0"))
    if (count <= 0 or any(Fraction(info[key]) != FPS for key in ("r_frame_rate", "avg_frame_rate"))
            or any(side.get("rotation", 0) % 360 for side in info.get("side_data_list", []))):
        raise ValueError("Expected nonempty 30 FPS video without rotation metadata")
    return {"frames": count, "fps": FPS, "width": info["width"], "height": info["height"]}


@contextmanager
def open_run(path, resume):
    if resume:
        if not (path / "state/manifest.json").is_file():
            raise ValueError("Resume requires a completed input manifest")
    else:
        path.mkdir()
    with (path / ".controller.lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream.fileno()


def prepare_input(video, run, resume=False, *, settings=None):
    """Normalize into an exclusively owned run; caller holds its lock."""
    state, source_dir = run / "state", run / "input"
    manifest_path, source = state / "manifest.json", source_dir / "source_30fps.mp4"
    identity = {"input": str(video), "input_sha256": digest(video), "settings": settings or {}}
    if resume:
        manifest = read_json(manifest_path)
        if (manifest.get("schema") != SCHEMA or any(manifest.get(k) != v for k, v in identity.items())
                or manifest.get("source") != str(source) or manifest.get("normalized_sha256") != digest(source)
                or any(manifest.get(k) != v for k, v in normalized_info(source).items())):
            raise RuntimeError("Original input, normalized timeline or run settings changed; refusing to resume")
        return manifest
    state.mkdir()
    source_dir.mkdir()
    probe_media(video)
    temporary = source_dir / "source.part.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-xerror", "-threads", "2", "-i", str(video),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
        "-vf", "fps=30:start_time=0,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
        "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ], check=True)
    info = normalized_info(temporary)
    if identity["input_sha256"] != digest(video):
        raise RuntimeError("Source changed during decoding; the partial video is not accepted")
    temporary.rename(source)
    manifest = {"schema": SCHEMA, **identity, "source": str(source),
                "normalized_sha256": digest(source), **info}
    write_json(manifest_path, manifest)
    return manifest


def stamp(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def run_stage(run, name, command, paths, inputs, validate, *, cwd, env, lock_fd, preflight=lambda: None):
    """Accept a stage only after validation and bind it to the exact inputs."""
    marker = run / "state" / f"{name}_DONE.json"
    context = {str(path): stamp(path) for path in inputs}
    command = list(map(str, command))
    if marker.exists():
        record = read_json(marker)
        if (record["command"] != command or record["inputs"] != context
                or record["outputs"] != {str(path): stamp(path) for path in paths}):
            raise RuntimeError(f"{name}: verified input, command or output has changed")
        validate()
        print(f"{name}: verified cache reused", flush=True)
        return
    if any(path.exists() for path in paths):
        raise RuntimeError(f"{name}: unverified partial output, refusing to overwrite")
    preflight()
    log = run / "logs" / f"{name}-{time.time_ns()}.log"
    print(f"{name}: running; log={log}", flush=True)
    with log.open("x") as out:
        result = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
    if result.returncode:
        raise RuntimeError(f"{name}: exit {result.returncode}; see {log}")
    if context != {str(path): stamp(path) for path in inputs}:
        raise RuntimeError(f"{name}: inputs changed while running")
    report = validate()
    write_json(marker, {"command": command, "inputs": context, "validation": report,
                        "outputs": {str(path): stamp(path) for path in paths}, "log": str(log)})
    print(f"{name}: verified {report}", flush=True)


def resources_available(gpu):
    free = int(subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).strip())
    mem = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    if free < 26 * 1024 or mem < 12 * 1024**2:
        raise RuntimeError(f"Insufficient memory: GPU {free} MiB free, RAM {mem // 1024} MiB available")


def runtime_settings(args):
    data, project, track = (p.resolve() for p in (args.data_root, args.project, args.tracking_code))
    recovery = args.recovery_config.resolve()
    weights = data / "bytetrack_reid_20261102/osnet_x0_25_msmt17.pth"
    budget = track / "tools/run_budgeted_inference.py"
    body = track / "exp/extract_all_bytetrack.py"
    whole = track / "exp/extract_wholebody_target.py"
    hands = project / "exp/extract_hamer_hands.py"
    frozen = {str(path): digest(path) for path in (recovery, weights, budget, body, whole, hands)}
    if frozen[str(weights)] != REID_SHA:
        raise ValueError("Appearance model hash does not match the known checkpoint")
    for path in (args.hsmr_python, args.wholebody_python, args.hamer_python):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Missing Python environment: {path}")
    paths = dict(data=data, project=project, track=track, recovery=recovery, weights=weights,
                 budget=budget, body=body, whole=whole, hands=hands)
    return {**{key: str(value) for key, value in paths.items()},
            "code_sha256": frozen, "gpu": args.gpu, "hsmr_python": str(args.hsmr_python.absolute()),
            "wholebody_python": str(args.wholebody_python.absolute()), "hamer_python": str(args.hamer_python.absolute())}


def extract_observations(run, manifest, lock_fd):
    import numpy as np

    settings = manifest["settings"]
    data, project, track, recovery, weights, budget, body_cli, whole_cli, hamer_cli = (
        Path(settings[key]) for key in ("data", "project", "track", "recovery", "weights",
                                        "budget", "body", "whole", "hands")
    )
    sys.path.insert(0, str(track))
    from baduanjin_tracking.io import load_targets
    from baduanjin_tracking.missing_target import validate_targets

    n, source = manifest["frames"], Path(manifest["source"])
    cache, temp = run / "cache", run / "tmp"
    for path in (cache, temp, run / "logs"):
        path.mkdir(exist_ok=True)
    poses, targets, detections, whole, hands = (
        cache / name for name in ("hsmr_30fps.npy", "targets_30fps.npz", "detections.json",
                                  "wholebody_30fps.npz", "hamer_30fps.npz")
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(settings["gpu"]), PYTHONPATH=os.pathsep.join(map(str, (track, project))),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2", TMPDIR=str(temp), MPLCONFIGDIR=str(temp / "matplotlib"))

    def stage(name, python, script, args, outputs, inputs, validator):
        for filename, expected in settings["code_sha256"].items():
            if digest(filename) != expected:
                raise RuntimeError(f"Pinned extraction dependency changed: {filename}")
        if manifest["normalized_sha256"] != digest(source):
            raise RuntimeError("Normalized source changed")
        command = [python, "-u", budget, "--lock", data / f"bytetrack_gpu{settings['gpu']}.lock",
                   "--minimum_free_gib", 26, "--fraction", ".35", script, *args]
        run_stage(run, name, command, outputs, [source, *inputs], validator, cwd=project, env=env,
                  lock_fd=lock_fd, preflight=lambda: resources_available(settings["gpu"]))

    def verified_targets():
        target = load_targets(targets, source_sha256=manifest["normalized_sha256"], fps=FPS)
        info = validate_targets(target, n)
        if target["metadata_dict"]["schema"] != "locked-person-v2":
            raise ValueError("Target cache lacks identity recovery metadata")
        return target, info

    def check_body():
        target, info = verified_targets()
        # This object cache is trusted only after our extractor wrote it or its stage digest was verified.
        frames = np.load(poses, allow_pickle=True)
        rows = read_json(detections)["frames"]
        if len(frames) != n or len(rows) != n:
            raise ValueError("HSMR frame count mismatch")
        for i, (frame, row) in enumerate(zip(frames, rows)):
            p = np.asarray(frame["poses"])
            if (frame["target_tracking"]["frame_index"] != i or row["frame_index"] != i
                    or row.get("detector_skipped") is not False or bool(len(p)) != bool(target["valid"][i])
                    or (len(p) and (p.shape != (1, 46) or not np.isfinite(p).all()))):
                raise ValueError(f"Unsafe identity or pose at frame {i}")
        return info

    def check_whole():
        target, _ = verified_targets()
        with np.load(whole, allow_pickle=False) as z:
            k, scores = z["keypoints"], z["scores"]
            if (k.shape != (n, 133, 2) or scores.shape != (n, 133)
                    or not np.array_equal(z["target_id"], target["target_id"])
                    or not np.array_equal(z["target_valid"], target["valid"])
                    or z["fps"].item() != FPS or z["source_sha256"].item() != manifest["normalized_sha256"]
                    or np.isfinite(k[~target["valid"]]).any() or z["frame_valid"][~target["valid"]].any()):
                raise ValueError("WholeBody source, identity or frames do not match")
            return {"frames": n, "valid_frames": int(z["frame_valid"].sum())}

    def check_hamer():
        target, _ = verified_targets()
        with np.load(hands, allow_pickle=False) as z:
            if (z["hand_pose"].shape != (n, 2, 15, 3, 3) or z["valid"].shape != (n, 2)
                    or z["fps"].item() != FPS or not np.array_equal(z["is_right"], [0, 1])
                    or z["width"].item() != manifest["width"] or z["height"].item() != manifest["height"]
                    or Path(z["source_video"].item()).resolve() != source
                    or Path(z["wholebody_npz"].item()).resolve() != whole
                    or z["valid"][~target["valid"]].any() or z["interpolated"].any()):
                raise ValueError("HaMeR source, side or frames do not match")
            return {"frames": n, "valid_hands": int(z["valid"].sum())}

    stage("01_hsmr", settings["hsmr_python"], body_cli,
          ["--hsmr_root", project, "--input", source, "--out", poses, "--targets_npz", targets,
           "--detections_json", detections, "--fps", FPS, "--scale", 480, "--seg", 5,
           "--chunk_frames", 8, "--det_bs", 1, "--det_mis", 512, "--rec_bs", 4,
           "--recover_target", "--reid_weights", weights, "--recovery_config", recovery,
           "--device", "cuda:0"], [poses, targets, detections], [weights, recovery], check_body)
    stage("02_wholebody", settings["wholebody_python"], whole_cli,
          ["--input", source, "--targets_npz", targets, "--out", whole, "--device", "cuda:0"],
          [whole], [targets], check_whole)
    stage("03_hamer", settings["hamer_python"], hamer_cli,
          ["--video", source, "--wholebody_npz", whole, "--hamer_root", project / "thirdparty/hamer",
           "--out", hands, "--fps", FPS, "--device", "cuda:0", "--batch_size", 2, "--amp",
           "--max_gap_s", 0, "--render_max_gap_s", 0], [hands], [targets, whole], check_hamer)


def native_outputs(run, manifest, lock_fd, args):
    s = manifest["settings"]
    data, project, track = map(Path, (s["data"], s["project"], s["track"]))
    package = Path(__file__).resolve().parent
    audit = (args.asset_audit or data/"data_outputs/skel_h/topology_audit_v1.json").resolve()
    assets = (args.model_assets or data/"data_inputs/body_models").resolve()
    mano = (args.mano_right or project/"thirdparty/hamer/_DATA/data/mano/MANO_RIGHT.pkl").resolve()
    skel_h_code = args.skel_h_code.resolve()
    if not (skel_h_code/"skel_h/anatomy.py").is_file():
        raise ValueError("Missing audited SKEL-H joint layout source")
    native_asset = assets/"skel/skel_male.pkl"
    teacher_asset = assets/"smplh/SMPLH_MALE.pkl"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s["gpu"]), PYOPENGL_PLATFORM="egl",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="2", TMPDIR=str(run/"tmp"),
               PYTHONPATH=os.pathsep.join(map(str, (package.parent, skel_h_code, track, project))))
    source = Path(manifest["source"])
    outdir = run/"output"
    outdir.mkdir(exist_ok=True)
    motion, video = outdir/"skel_h_motion.npz", outdir/"skel_h_native.mp4"
    body_code = [package/"model.py", package/"stage_worker.py", skel_h_code/"skel_h/anatomy.py"]
    fit_code = [package/name for name in ("video_pipeline.py", "fit.py", "motion.py", "retarget.py")]
    wrist_flags = ["--align-wrists"] if args.align_wrists else []
    if wrist_flags:
        fit_code.append(package/"wrist_alignment.py")
    observations = [run/"cache"/name for name in ("hsmr_30fps.npy", "targets_30fps.npz",
                                                  "wholebody_30fps.npz", "hamer_30fps.npz")]
    observed_metadata = [run/"state"/name for name in ("manifest.json", "01_hsmr_DONE.json",
                                                        "02_wholebody_DONE.json", "03_hamer_DONE.json")]

    def command(stage, *flags):
        return [s["hsmr_python"], "-u", s["budget"], "--lock", data/f"bytetrack_gpu{s['gpu']}.lock",
                "--minimum_free_gib", 26, "--fraction", ".35", package/"stage_worker.py", stage, *flags]

    def native_stage(name, cmd, paths, inputs, check):
        if stamp(source)["sha256"] != manifest["normalized_sha256"]:
            raise RuntimeError("Source changed before SKEL-H output")
        run_stage(run, name, cmd, paths, [source, audit, native_asset, teacher_asset, *body_code, *inputs],
                  check, cwd=project, env=env, lock_fd=lock_fd,
                  preflight=lambda: resources_available(s["gpu"]))

    def check_motion():
        import numpy as np
        info = read_json(motion.with_suffix(".json"))
        with np.load(motion, allow_pickle=False) as z:
            meta = json.loads(z["metadata_json"].item())
            valid = z["hand_valid"]
            if (meta["schema"] != MOTION_SCHEMA or meta["source_sha256"] != manifest["normalized_sha256"]
                    or not np.array_equal(z["frame_index"], np.arange(manifest["frames"]))
                    or valid[~z["target_valid"]].any() or (z["q_hand"][~valid] != 0).any()):
                raise ValueError("Unsafe motion output")
        return {"frames": manifest["frames"], "fit_both": info["fit_both"],
                "fit_left": info["fit_left"], "fit_right": info["fit_right"]}

    def check_video():
        info = normalized_info(video)
        if info["frames"] != manifest["frames"]:
            raise ValueError("Expected exact input frame count in the render")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
                        "-f", "null", "-"], check=True)
        return info

    native_stage("04_motion", command("motion", "--run", run, "--assets", assets, "--audit", audit,
                                      "--mano-right", mano, "--device", "cuda:0", "--out", motion, *wrist_flags),
                 [motion, motion.with_suffix(".json")], [mano, *fit_code, *observations, *observed_metadata],
                 check_motion)
    native_stage("05_video", command("render", "--motion", motion, "--video", source, "--assets", assets,
                                     "--audit", audit, "--out", video, "--device", "cuda:0", "--batch-size", 8),
                 [video], [motion, package/"render_video.py"], check_video)
    print(f"Ready: {video}\nReproducible motion: {motion}", flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path, help="Source video, the only media input")
    ap.add_argument("--out-dir", type=Path, required=True, help="New independent run; parent must exist")
    ap.add_argument("--resume", action="store_true", help="Resume only from a SHA-256-verified run")
    ap.add_argument("--prepare-only", action="store_true", help="Only validate and normalize the video")
    ap.add_argument("--extract-only", action="store_true", help="Stop after verified body/hand observations")
    ap.add_argument("--gpu", type=int, choices=range(8), default=0)
    ap.add_argument("--align-wrists", action="store_true", help="Refine native arms before fitting the fingers")
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--project", type=Path, default=PROJECT)
    ap.add_argument("--tracking-code", type=Path, default=TRACK_CODE)
    ap.add_argument("--recovery-config", type=Path, default=RECOVERY_DEFAULT)
    ap.add_argument("--hsmr-python", type=Path, default=PY_HSMR)
    ap.add_argument("--wholebody-python", type=Path, default=PY_WHOLEBODY)
    ap.add_argument("--hamer-python", type=Path, default=PY_HAMER)
    ap.add_argument("--skel-h-code", type=Path, default=Path("/home/zyq/SKEL-H-stage41"))
    ap.add_argument("--model-assets", type=Path)
    ap.add_argument("--asset-audit", type=Path)
    ap.add_argument("--mano-right", type=Path, help="Audited neutral axes only; never rendered")
    return ap


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    video, run = args.video.resolve(), args.out_dir.resolve()
    if not video.is_file():
        ap.error(f"video not found: {video}")
    check_binaries()
    settings = {} if args.prepare_only else runtime_settings(args)
    with open_run(run, args.resume) as lock_fd:
        manifest = prepare_input(video, run, args.resume, settings=settings)
        print(json.dumps(manifest, ensure_ascii=False), flush=True)
        if not args.prepare_only:
            extract_observations(run, manifest, lock_fd)
            if not args.extract_only:
                native_outputs(run, manifest, lock_fd, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"SKEL-H: {error}", file=sys.stderr)
        sys.exit(1)
