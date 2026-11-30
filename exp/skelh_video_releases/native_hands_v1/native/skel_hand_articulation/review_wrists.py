"""Compare absolute (not recentered) projections from two motions for the same verified source."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .fit import project, TIPS
from .model import finger_keypoints
from .motion import WB_HAND, verified_stage_output
from .render_video import load_motion, model_for_motion
from .video_pipeline import digest, read_json, write_json
from .wrist_alignment import arm_indices
from skel.kin_skel import pose_param_names, skel_joints_name


@torch.no_grad()
def review(run, motion, out, assets, audit, frames):
    old_file = run / "output/skel_h_motion.npz"
    verified_stage_output(run, "04_motion", old_file)
    meta, old = load_motion(old_file)
    new_meta, new = load_motion(motion)
    source = Path(read_json(run / "state/manifest.json")["source"])
    assert digest(source) == meta["source_sha256"] == new_meta["source_sha256"]
    for key in ("frame_index", "betas", "trans", "camera_k", "camera_t", "target_valid"):
        assert np.array_equal(old[key], new[key]), key
    cols = arm_indices(pose_param_names)
    other = np.setdiff1d(np.arange(46), np.ravel(cols))
    assert np.array_equal(old["poses"][:, other], new["poses"][:, other])
    model = model_for_motion(new_meta, assets, audit, "cpu")
    whole = run / "cache/wholebody_30fps.npz"
    verified_stage_output(run, "02_wholebody", whole)
    with np.load(whole) as obs:
        observations, scores = obs["keypoints"], obs["scores"]
    assert all(old["target_valid"][frames])
    def read(data):
        t = lambda key: torch.from_numpy(data[key][frames])
        body = model.body(t("poses"), t("betas"), t("trans"), skelmesh=False)
        frame = model.hand_frame(body)
        uv = project(finger_keypoints(t("q_hand"), *frame), t("camera_k"), t("camera_t"))
        elbows = getattr(body, "joints_backup", body.joints)[:, [skel_joints_name.index("ulna_"+s) for s in ("l","r")]]
        el = project(elbows[:, :, None], t("camera_k"), t("camera_t"))[:, :, 0]
        return uv.numpy(), el.numpy()
    uv0, e0 = read(old)
    uv1, e1 = read(new)
    observed = observations[frames][:, WB_HAND]
    dist = lambda x,y: np.linalg.norm(x-y, axis=-1)
    old_err, new_err = dist(uv0,observed), dist(uv1,observed)
    va, vb = old["hand_valid"], new["hand_valid"]
    result = {"new_valid": int((vb & ~va).sum()), "lost_valid": int((va & ~vb).sum()),
              "both_before_after": [int(v.all(1).sum()) for v in (va,vb)],
              "wrist_mismatch_before_after": [int((d["hand_reason"] == "wrist_mismatch").sum()) for d in (old,new)],
              "source_sha256": meta["source_sha256"], "motion_sha256": digest(motion), "samples": []}
    capture=cv2.VideoCapture(str(source))
    for j,i in enumerate(frames):
        capture.set(1, i)
        ok, img=capture.read()
        if not ok: raise ValueError("Cannot decode requested frame")
        row={"frame":i,"hands":[]}
        for side in range(2):
            sc=scores[i,WB_HAND[side]]
            tips=np.array(TIPS)[sc[list(TIPS)]>=.4]
            wrist=observed[j,side,0]
            assert np.isfinite(wrist).all()
            row["hands"].append(dict(
                wrist_px=[float(a[j,side,0]) for a in (old_err,new_err)],
                tip_mean_px=[float(np.mean(a[j,side,tips])) for a in (old_err,new_err)] if len(tips) else None,
                elbow_shift_px=float(dist(e0[j,side],e1[j,side])),
                status=[str(d["hand_reason"][i,side]) for d in (old,new)]))
            # Keep both model projections at their true image coordinates.
            for point,color in ((uv0[j,side,0],(40,50,235)),(uv1[j,side,0],(255,165,0))):
                cv2.circle(img,tuple(np.rint(point).astype(int)),7,color,2,cv2.LINE_AA)
            cv2.drawMarker(img,tuple(np.rint(wrist).astype(int)),(30,240,40),cv2.MARKER_CROSS,12,2)
        result["samples"].append(row)
        if not cv2.imwrite(str(out/f"wrist_{i}.jpg"),img): raise IOError("Cannot write comparison")
    capture.release()
    write_json(out/"comparison.json",result)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("run","motion","out","assets","audit"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--frames",nargs="+",type=int,required=True)
    a=ap.parse_args()
    a.out.mkdir()
    torch.set_num_threads(2)
    review(a.run,a.motion,a.out,a.assets,a.audit,a.frames)
