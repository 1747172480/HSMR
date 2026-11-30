"""Fuse tracked 2-D observations with direct HaMeR predictions in original image pixels."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile

import numpy as np


def save_packet(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def project_hamer(hamer):
    joints = hamer['joints3d'].astype(np.float32)
    cam = joints + hamer['cam_t'][:, :, None]
    depth = cam[..., 2:3]
    uv = np.divide(cam[..., :2], depth, out=np.full_like(cam[..., :2], np.nan), where=depth > 0)
    uv *= float(hamer['focal_length'])
    uv += np.array([int(hamer['width']),int(hamer['height'])], np.float32) / 2
    ok = (hamer['processed'] & hamer['raw_valid'] & hamer['valid'] & ~hamer['interpolated']
          & (hamer['confidence'] >= .40) & np.isfinite(uv).all((2, 3)))
    return joints, uv, ok


def assess_identity(points, present, wrist, wrist_score, shoulder, scale, epoch, frames, reference=None):
    """Require the body wrist and reject short switches bracketed by the same moving person."""
    distance = np.linalg.norm(points[:, :, 0] - wrist, axis=-1)
    other = np.linalg.norm(points[:, :, 0] - wrist[:, ::-1], axis=-1)
    usable = present & (wrist_score >= .25) & np.isfinite(shoulder).all(1)[:, None]
    own = distance <= .28 * scale[:, None]
    side = ((wrist_score[:, ::-1] < .25) | (other > distance + .035 * scale[:, None]))
    spatial = usable & own & side
    # Remove whole-person translation before checking for a short excursion to a bystander.
    center = points.mean(axis=2) - shoulder[:, None]
    baseline,baseline_ok = (center,spatial) if reference is None else reference
    accepted = spatial.copy()
    for t, h in np.argwhere(spatial):
        if t < 4 or t+4 >= len(frames):
            continue
        prior = np.arange(max(0,t-10),t)
        after = np.arange(t+1,min(len(frames),t+11))
        # An invalid tracking interval, epoch change or source-frame discontinuity breaks the chain.
        for idx in (prior,after):
            invalid = (epoch[idx] != epoch[t]) | (frames[idx]-frames[t] != idx-t)
            if invalid.any():
                if idx[0] < t:
                    prior = idx[idx > idx[invalid][-1]]
                else:
                    after = idx[idx < idx[invalid][0]]
        prior = prior[baseline_ok[prior,h]]
        after = after[baseline_ok[after,h]]
        if min(len(prior),len(after)) < 4:
            continue
        a,b = (np.median(baseline[ids,h],axis=0) for ids in (prior,after))
        # A legitimate reach with a large end-to-end displacement must not look like an identity switch.
        anchor = np.linalg.norm(a-b)
        away = min(np.linalg.norm(center[t,h]-a),np.linalg.norm(center[t,h]-b))
        if anchor < .10*scale[t] and away > max(.12*scale[t],1.8*anchor):
            accepted[t,h] = False
    return accepted


def mp_for_timeline(packet, frames, source):
    points = np.full((len(frames),2,21,2),np.nan,np.float32)
    valid = np.zeros((len(frames),2),bool)
    if packet is None:
        return points,valid
    key = 'source_sha256' if 'source_sha256' in packet else 'source'
    if str(packet[key]) != source:
        raise ValueError('MediaPipe and WholeBody video fingerprints differ')
    idx = np.asarray(packet['frames'])
    if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or np.any(np.diff(idx)<=0)
            or np.any(idx<0) or np.any(idx>=len(frames))):
        raise ValueError('Invalid MediaPipe frame indices')
    data = packet['mp_points']; mask = packet['mp_valid']
    if data.shape != (len(idx),2,21,2) or mask.shape != (len(idx),2):
        raise ValueError('Invalid MediaPipe bilateral array shapes')
    points[idx] = data
    valid[idx] = mask & np.isfinite(data).all((2,3))
    return points,valid


def prepare_observations(wholebody, hamer, *, tracking=None, mediapipe=None):
    keypoints, confidence = wholebody['keypoints'], wholebody['scores']
    n = len(keypoints); frames = np.arange(n)
    target = wholebody['target_valid'].astype(bool)
    if (keypoints.shape != (n,133,2) or confidence.shape != (n,133) or target.shape != (n,)
            or not np.array_equal(hamer['is_right'], [0,1])
            or any(float(wholebody[k]) != float(hamer[k]) for k in ('width','height','fps'))):
        raise ValueError('Incompatible WholeBody/HaMeR side, timeline, or pixel metadata')
    epoch = wholebody['target_id'].astype(np.int64).copy()
    if tracking is not None:
        if not (np.array_equal(tracking['valid'],target) and np.array_equal(tracking['target_id'],epoch)
                and np.array_equal(tracking['frame_index'],frames)):
            raise ValueError('Target and WholeBody identities or timelines differ')
        epoch = tracking['identity_epoch'].astype(np.int64).copy()
    epoch[~target] = -1
    source = str(wholebody['source_sha256'])
    joints, hp, hraw = project_hamer(hamer)
    if hp.shape != (n,2,21,2):
        raise ValueError('HaMeR and WholeBody frame counts differ')
    wp = keypoints[:,91:].reshape(n,2,21,2); ws = confidence[:,91:].reshape(n,2,21)
    mp, mraw = mp_for_timeline(mediapipe,frames,source)
    shoulder = keypoints[:,5:7].mean(1)
    torso = np.linalg.norm(shoulder-keypoints[:,11:13].mean(1),axis=-1)
    width = np.linalg.norm(keypoints[:,5]-keypoints[:,6],axis=-1)
    scale = np.clip(np.maximum(torso,width), np.hypot(int(wholebody['width']),int(wholebody['height']))*.035,
                    np.hypot(int(wholebody['width']),int(wholebody['height']))*.8)
    wrist = keypoints[:,9:11]; wrist_score = confidence[:,9:11]
    def check(p,mask,reference=None):
        return assess_identity(p,mask&target[:,None],wrist,wrist_score,shoulder,scale,epoch,frames,reference)
    hok = check(hp,hraw)
    anchor = hp.mean(axis=2)-shoulder[:,None], hok
    mok = check(mp,mraw,anchor)
    wok = check(wp,(ws>=.4).sum(2)>=6,anchor)
    # Compare shape with the wrist translation removed, without introducing image-space scale or rotation.
    diff = np.linalg.norm((mp-mp[:,:,:1])-(hp-hp[:,:,:1]),axis=-1)
    proposal = (mok & hok & (np.median(diff,axis=2)<.065*scale[:,None])
                & (np.linalg.norm(mp[:,:,0]-hp[:,:,0],axis=-1)<.095*scale[:,None]))
    point_agreement = diff < .08*scale[:,None,None]
    points = np.full_like(hp,np.nan); scores = np.zeros((n,2,21),np.float32)
    method = np.zeros((n,2),np.uint8)
    # A WB crop that caused a HaMeR identity switch is never allowed to quietly replace the rejected hand.
    wuse = (~hraw) & wok
    points[wuse] = wp[wuse];scores[wuse] = np.where(np.isfinite(wp[wuse]).all(-1),ws[wuse],0);method[wuse]=1
    muse = (~hraw)&mok
    # An independent MP candidate is usable during a HaMeR failure only with a corroborating WB body/hand track.
    cross = np.linalg.norm(mp-wp,axis=-1)
    agree = ((cross < .12*scale[:,None,None]) & (ws>=.4)).sum(2)>=5
    muse &= wok & agree
    points[muse] = mp[muse];scores[muse] = .7;method[muse]=2
    points[hok] = hp[hok];scores[hok] = .95;method[hok]=3
    mix = proposal[:,:,None] & point_agreement
    points[mix] += .15 * (mp[mix]-points[mix]);method[proposal]=4
    valid = method>0
    return dict(frames=frames,points=points,scores=scores,valid=valid,source3d=joints,source3d_valid=hok,
                hamer_uv=hp,method=method,method_names=np.array(['missing','wholebody','mediapipe','hamer','hamer+mediapipe']),
                hamer_raw=hraw,hamer_identity_valid=hok,mp_raw=mraw,mp_identity_valid=mok,wb_identity_valid=wok,
                source_sha256=np.array(source),fps=wholebody['fps'],width=wholebody['width'],height=wholebody['height'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('wholebody','hamer','targets','mediapipe','out'):
        parser.add_argument('--'+name,type=Path,required=name not in ('targets','mediapipe'))
    args = parser.parse_args()
    with ExitStack() as files:
        def load(p):
            return files.enter_context(np.load(p,allow_pickle=False)) if p else None
        observations = prepare_observations(load(args.wholebody),load(args.hamer),tracking=load(args.targets),mediapipe=load(args.mediapipe))
    save_packet(args.out,observations)
    print(dict(zip(observations['method_names'].tolist(),np.bincount(observations['method'].ravel(),minlength=5).tolist())))


if __name__=='__main__':
    main()
