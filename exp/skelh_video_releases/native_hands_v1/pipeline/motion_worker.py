"""Build replayable native SKEL-H parameters from verified source-aligned observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_hand_fit import arm_columns, fit_native_arms, smooth_native_sequence
from skel_hand_articulation.fit import project
from skel_hand_articulation.model import ArticulatedSKEL, finger_keypoints
from skel_hand_articulation.motion import build_motion, verified_stage_output
from skel_hand_articulation.render_video import load_motion, model_for_motion
from skel_hand_articulation.retarget import load_mano_bases, load_verified_hamer
from skel_hand_articulation.video_pipeline import read_json, write_json


def base_motion(run, assets, audit, mano, device):
    path = run / 'output/skel_h_motion.npz'
    if (run / 'state/04_motion_DONE.json').is_file():
        verified_stage_output(run, '04_motion', path)
        meta, data = load_motion(path)
        return meta, data
    data, _ = build_motion(run, assets, audit, mano, device, align_wrist=True)
    meta = json.loads(data.pop('metadata_json').item())
    return meta, data


def masked_error(projection, observation, scores):
    seen = np.isfinite(observation).all(-1) & (scores >= .4)
    delta = np.where(seen[..., None], observation - projection, 0)
    error = np.sqrt((delta**2).sum((-1, -2)) / np.maximum(1, seen.sum(-1)))
    scale = np.linalg.norm(np.where(seen[..., None], observation - observation[:, :, :1], 0), axis=-1).max(-1)
    wrist = np.linalg.norm(projection[:, :, 0] - observation[:, :, 0], axis=-1)
    return error, scale, wrist, seen


def run(args):
    run = args.run.resolve()
    meta, data = base_motion(run, args.assets, args.audit, args.mano_right, args.device)
    manifest = read_json(run/'state/manifest.json')
    with np.load(args.observations, allow_pickle=False) as raw:
        obs = dict(raw)
    if (meta['source_sha256'] != manifest['normalized_sha256'] or str(obs['source_sha256']) != meta['source_sha256']
            or not np.array_equal(obs['frames'], data['frame_index']) or int(obs['fps']) != meta['fps']
            or [int(obs['width']), int(obs['height'])] != meta['size']):
        raise ValueError('Observation timeline differs from the native motion')
    model = model_for_motion(meta, args.assets, args.audit, args.device)
    cols = arm_columns(args.device).cpu().numpy()
    direct = load_verified_hamer(
        run/'cache/hamer_30fps.npz', Path(manifest['source']), run/'state/manifest.json',
        run/'state/03_hamer_DONE.json', data['target_valid'], meta['fps'], tuple(meta['size']),
        load_mano_bases(args.mano_right, args.audit), model.neutral_lateral_signs.cpu().numpy(), min_confidence=.4)
    n = len(obs['frames'])
    old_valid = data['hand_valid'].copy()
    old_uv = np.full((n, 2, 21, 2), np.nan, np.float32)
    final_uv = old_uv.copy()
    chosen = np.zeros((n, 2), np.uint8)
    ids = np.flatnonzero(data['target_valid'])
    unsafe = obs['hamer_raw'] & ~obs['hamer_identity_valid']

    def tensor(x):
        return torch.as_tensor(x, device=args.device)
    def as_np(x):
        return x.detach().cpu().numpy()
    def project_native(poses, q, betas, trans, k, t):
        with torch.no_grad():
            body = model.body(poses=poses, betas=betas, trans=trans, skelmesh=False)
            return as_np(project(finger_keypoints(q, *model.hand_frame(body)), k, t))

    for start in range(0, len(ids), args.batch_size):
        ix = ids[start:start + args.batch_size]
        poses, betas, trans, k, t = [tensor(data[key][ix]) for key in ('poses','betas','trans','camera_k','camera_t')]
        baseline = old_valid[ix]
        q0 = data['q_hand'][ix]
        orig = project_native(poses, tensor(q0), betas, trans, k, t)
        old_uv[ix] = orig
        initial = np.where(baseline[..., None], q0, direct.angles[ix])
        eligible = obs['valid'][ix] & obs['source3d_valid'][ix] & ~unsafe[ix]
        # Bodies outside the shared target mask never enter the optimizer.
        candidate = fit_native_arms(model, poses, betas, trans, k, t,
                    tensor(obs['points'][ix]), tensor(obs['scores'][ix]), tensor(obs['source3d'][ix]),
                    tensor(obs['hamer_uv'][ix]), tensor(eligible), tensor(initial),
                    arm_steps=args.arm_steps, finger_steps=args.finger_steps)
        use = as_np(candidate['valid'])
        newposes = as_np(candidate['poses'])
        newq = as_np(candidate['q_hand'])
        # An old accepted hand may survive only if today's independent identity and absolute image checks pass.
        before, span, wrist, seen = masked_error(orig, obs['points'][ix], obs['scores'][ix])
        keep = baseline & obs['valid'][ix] & ~unsafe[ix] & (seen.sum(-1) >= 6)
        keep &= np.isfinite(before) & (before <= .22 * span + 1.5) & (wrist <= .32 * span + 2)
        proposed_error = masked_error(as_np(candidate['projection']), obs['points'][ix], obs['scores'][ix])[0]
        use &= ~keep | (proposed_error <= before + .35)
        for side, indices in enumerate(cols):
            newposes[:, indices] = np.where(use[:, side, None], newposes[:, indices], data['poses'][ix][:,indices])
        final_valid = keep | use
        finalq = np.where(use[..., None], newq, np.where(keep[..., None], q0, 0)).astype(np.float32)
        replay = project_native(tensor(newposes), tensor(finalq), betas, trans, k, t)
        if use.any() and not np.allclose(replay[use], as_np(candidate['projection'])[use], atol=.20, rtol=0):
            raise ValueError('Optimized hand coordinates differ from native skeleton replay')
        values = masked_error(replay, obs['points'][ix], obs['scores'][ix])[0]
        why = np.full(final_valid.shape, 'fit_rejected', dtype='<U32')
        why[~obs['valid'][ix]] = 'observation_missing'
        why[unsafe[ix]] = 'identity_rejected'
        why[final_valid] = 'ok'
        data['poses'][ix] = newposes
        data['q_hand'][ix] = finalq
        data['hand_valid'][ix] = final_valid
        data['hand_reason'][ix] = why
        data['hand_before_px'][ix] = np.where(final_valid, before, np.nan)
        data['hand_after_px'][ix] = np.where(final_valid, values, np.nan)
        final_uv[ix] = np.where(final_valid[..., None, None], replay, np.nan)
        chosen[ix] = np.where(use, 2, np.where(keep, 1, 0))
        if start % (args.batch_size * 12) == 0:
            print('Native hand fit', start + len(ix), '/', len(ids), flush=True)
    if len(ids):
        with np.load(run/'cache/targets_30fps.npz') as tracking:
            epoch = tensor(tracking['identity_epoch'][ids])
        with torch.no_grad():
            p, q, uv, _ = smooth_native_sequence(
                model, *(tensor(data[key][ids]) for key in ('poses','betas','trans','camera_k','camera_t','q_hand')),
                tensor(chosen[ids] == 2), tensor(obs['hamer_uv'][ids]), tensor(data['frame_index'][ids]),
                epoch, batch_size=args.batch_size)
        data['poses'][ids], data['q_hand'][ids] = as_np(p), as_np(q)
        replay = as_np(uv)
        valid = data['hand_valid'][ids]
        final_uv[ids] = np.where(valid[...,None,None], replay, np.nan)
        error = masked_error(replay, obs['points'][ids], obs['scores'][ids])[0]
        data['hand_after_px'][ids] = np.where(valid, error, np.nan)
    meta.update(hand_solver='native-arm-palm-fingers-v1', hand_observation='tracked RGB and HaMeR',
                hand_error_metric='absolute original-pixel RMS of measured input keypoints')
    data['metadata_json'] = np.array(json.dumps(meta, sort_keys=True))
    np.savez_compressed(args.out/'skel_h_motion.npz', **data)
    load_motion(args.out/'skel_h_motion.npz')
    np.savez_compressed(args.out/'hand_diagnostics.npz', frames=obs['frames'], old_valid=old_valid,
                        old_projection=old_uv, projection=final_uv, valid=data['hand_valid'],
                        method=chosen, method_names=['rejected', 'verified_baseline','native_refit'],
                        witness=obs['method'], source_sha256=meta['source_sha256'])
    write_json(args.out/'skel_h_motion.json',
               {'frames':n, 'fit_left':int(data['hand_valid'][:,0].sum()),
                'fit_right':int(data['hand_valid'][:,1].sum()), 'fit_both':int(data['hand_valid'].all(1).sum()),
                'accepted_native':(chosen==2).sum(0).tolist(),'accepted_prior':(chosen==1).sum(0).tolist(),
                'identity_rejected':unsafe.sum(0).tolist(), 'source_sha256':meta['source_sha256']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','observations','assets','audit','mano-right','out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--arm-steps', type=int, default=55)
    parser.add_argument('--finger-steps', type=int, default=65)
    torch.set_num_threads(2)
    run(parser.parse_args())
