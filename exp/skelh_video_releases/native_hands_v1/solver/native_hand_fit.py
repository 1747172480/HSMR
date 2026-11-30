"""Fit the native SKEL arm and SKEL-H finger angles against the tracked hand."""
import torch
import torch.nn.functional as F

from skel.kin_skel import pose_param_names, skel_joints_name
from skel_hand_articulation.fit import angle_bounds, project
from skel_hand_articulation.model import finger_keypoints, parent_offsets


def _rotate(r, x):
    return (r @ x.unsqueeze(-1)).squeeze(-1)


def arm_columns(device):
    names = []
    for side in ('l','r'):
        names.append([f'shoulder_{side}_{a}' for a in 'xyz'] +
                     [f'elbow_flexion_{side}', f'pro_sup_{side}',f'wrist_flexion_{side}', f'wrist_deviation_{side}'])
    return torch.tensor([[pose_param_names.index(name) for name in side] for side in names], device=device)


def _cross_matrix(axis):
    x,y,z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],dim=-1).reshape(*x.shape,3,3)


class ArmChain:
    """The native shoulder→ulna→radius→hand chain; cache its fixed body geometry."""
    @torch.no_grad()
    def __init__(self, model, original, poses):
        self.columns = arm_columns(poses.device)
        self.reference = poses[:,self.columns]
        inds = [[skel_joints_name.index(f'{joint}_{side}') for joint in ('scapula','humerus','ulna','radius','hand')]
                for side in ('l','r')]
        ids = torch.tensor(inds, device=poses.device)
        rest = original.joints_tpose
        basis = model.body.compute_bone_orientation(rest, parent_offsets(rest, model.body.parent))
        self.upper_global = original.joints_ori[:,ids[:,0]] @ basis[:,ids[:,0]].transpose(-1,-2)
        self.shoulder = getattr(original,'joints_backup',original.joints)[:,ids[:,1]]
        self.offsets = (rest[:,ids[:,2:]]-rest[:,ids[:,1:-1]]).unbind(2)
        apose = model.body.apose_rel_transfo[:,:3,:3]
        bone_basis = basis[:,ids[:,1:]] @ apose[ids[:,1:]].transpose(-1,-2)
        arm_x = []
        for side in inds:
            axes = []
            for ix in side[1:]:
                joint = model.body.joints_dict[ix]
                axes.append(joint.axis * joint.axis_flip.reshape(-1,1))
            arm_x.append(torch.cat(axes))
        axes = torch.stack(arm_x)
        # Carry the native OpenSim axes into the subject's rest-body coordinates.
        axes = _rotate(bone_basis[:,:,[0,0,0,1,2,3,3]],axes[None])
        self.axis_length = torch.linalg.vector_norm(axes,dim=-1)
        k = _cross_matrix(axes/self.axis_length[...,None].clamp_min(1e-9))
        self.K, self.K2 = k, k@k
        self.I = torch.eye(3, device=poses.device, dtype=poses.dtype)
        self.fixed_hand = model.hand_frame(original)[:3]

    def apply(self, arm):
        rad = (arm*self.axis_length)[...,None,None]
        m = self.I+torch.sin(rad)*self.K + (1.-torch.cos(rad))*self.K2
        # CustomJoint left-multiplies elementary rotations in declaration order.
        r = self.upper_global @ m[:,:,2] @ m[:,:,1] @ m[:,:,0]
        elbow = self.shoulder + _rotate(r,self.offsets[0])
        r = r @ m[:,:,3]
        radius = elbow + _rotate(r,self.offsets[1])
        r = r @ m[:,:,4]
        wrist = radius + _rotate(r,self.offsets[2])
        wr = r @ m[:,:,6] @ m[:,:,5]
        return (*self.fixed_hand,wrist,wr), elbow


def _norm(x):
    return torch.linalg.vector_norm(x,dim=-1)


def fit_native_arms(model, poses, betas, trans, camera_k, camera_t, points, scores, source3d,
                    hamer_uv, valid, initial, *, arm_steps=55, finger_steps=65):
    """Return native replay poses, angles, mask, pre/post absolute pixel RMS and projections.

    Tensors share device and floating dtype. Inputs are N x two anatomical sides (left, right)
    in COCO wrist+digit order. 'points' can be fused detector measurements; 'hamer_uv' and
    'source3d' are same-frame camera-axis HaMeR predictions. 'valid' must already identify the
    intended person's side and a reliable HaMeR observation. Rejected proposals preserve the
    original body poses and initial finger values. The caller may use its existing baseline.
    """
    if points.shape != (len(poses),2,21,2) or source3d.shape != (*points.shape[:-1],3):
        raise ValueError('Expected aligned bilateral 21-joint inputs')
    if valid.dtype != torch.bool or valid.shape != poses[:,[0,1]].shape:
        raise ValueError('Expected per-side validity')
    with torch.no_grad():
        original = model.body(poses=poses,betas=betas,trans=trans,skelmesh=False)
        chain = ArmChain(model,original,poses)
        base_arm = chain.reference
        hand0, elbow0 = chain.apply(base_arm)
        frame0 = model.hand_frame(original)
        if not torch.allclose(hand0[3],frame0[3],atol=1e-5) or not torch.allclose(hand0[4],frame0[4],atol=2e-5):
            raise ValueError('Fast native arm FK differs from SKEL body reference')
        side_ok = valid & torch.isfinite(hamer_uv).all((-1,-2)) & torch.isfinite(source3d).all((-1,-2))
        seen = torch.isfinite(points).all(-1) & torch.isfinite(scores) & (scores>=.35)
        uv_target = hamer_uv.nan_to_num(nan=0.,posinf=0.,neginf=0.)
        src = source3d.nan_to_num(nan=0.,posinf=0.,neginf=0.)
        obs = points.nan_to_num(nan=0.,posinf=0.,neginf=0.)
        palm_ids = [0,5,9,13,17]
        # Projected palm can collapse for a side-on hand. Use all digit extents for the image scale.
        uv_root = uv_target[:,:,:1]
        scale = _norm(uv_target-uv_root).amax(-1).clamp_min(12)
        palm_length = _norm(src[:,:,9]-src[:,:,0]).clamp_min(.02)
        neutral = finger_keypoints(torch.zeros_like(initial),*frame0)
        true_length = _norm(neutral[:,:,9]-neutral[:,:,0])
        if (true_length<.015).any():
            raise ValueError('Degenerate native palm')
        src_delta = (src-src[:,:,:1]) / palm_length[...,None,None]
        elbow_uv = project(elbow0[:,:,None],camera_k,camera_t)[:,:,0]
        lo,hi = angle_bounds(initial)
        init = initial.nan_to_num().clamp(lo,hi)
        uv0 = project(finger_keypoints(init,*frame0),camera_k,camera_t)
        err0 = (_norm(uv0-uv_target).square().mean(-1)).sqrt()
        wrist_error = _norm(uv0[:,:,0]-uv_root[:,:,0])
        other_wrist = _norm(uv0.flip(1)[:,:,0]-uv_root[:,:,0])
        # Conservative image/side association. Absolute limits scale with the observed hand.
        side_ok &= (wrist_error <= 1.35*scale+5) & (other_wrist+8>wrist_error)
        side_ok &= (_norm(uv_target-uv_root).amax(-1)>=9) & (_norm(src[:,:,9]-src[:,:,0])>.025)
        optical_weight = torch.where(seen,scores.nan_to_num().clamp(0,1),0.)
        agreement = _norm(obs-uv_target)/scale[...,None]
        optical_weight *= (1. - agreement/.50).clamp(0,1)
        uv_goal = uv_target + (obs-uv_target)*(.30*optical_weight)[...,None]
        src_delta = src_delta.detach()
        lower = base_arm.new_tensor([-.38,-.38,-.38,-.45,-1.60,-1.55,-.80])
        upper = -lower
        # Shoulder/elbow pose change is limited; wrist and forearm use anatomical angle limits.
        arm_min = torch.cat((base_arm[...,:4]+lower[:4],
                              torch.minimum(base_arm[...,4:],lower[4:])),dim=-1)
        arm_max = torch.cat((base_arm[...,:4]+upper[:4],
                              torch.maximum(base_arm[...,4:],upper[4:])),dim=-1)
        elbow_length = _norm(elbow0-chain.shoulder).clamp_min(.06)
    arm = base_arm.clone().requires_grad_(True)
    q = init.clone().requires_grad_(True)
    absolute = lambda a,b: F.smooth_l1_loss(a,b,reduction='none',beta=.10).sum(-1)

    def cost(fingers):
        frame, el = chain.apply(arm)
        if fingers:
            xyz = finger_keypoints(q,*frame)
            goal2 = uv_goal
            goal3 = src_delta
        else:
            base = neutral[:,:,palm_ids]-frame0[3][:,:,None]
            xyz = frame[3][:,:,None] + _rotate((frame[4]@frame0[4].transpose(-1,-2)).unsqueeze(2),base)
            goal2 = uv_goal[:,:,palm_ids]
            goal3 = src_delta[:,:,palm_ids]
        uv = project(xyz,camera_k,camera_t)
        imerr = (uv-goal2)/scale[...,None,None]
        world = (xyz-xyz[:,:,:1])/true_length[...,None,None]
        image_loss = absolute(imerr,torch.zeros_like(imerr)).mean(-1)
        world_loss = absolute(world,goal3).mean(-1)
        el_uv = project(el[:,:,None],camera_k,camera_t)[:,:,0]
        # Keep the elbow and upper arm near the body estimator while allowing a small wrist correction.
        elbow_penalty = ((el_uv-elbow_uv)/scale[...,None]).square().mean(-1)
        elbow_3d = (_norm(el-elbow0)/elbow_length).square()
        penalty = (.07*(arm[...,:4]-base_arm[...,:4]).square().mean(-1)+
                   .002*(arm[...,4:]-base_arm[...,4:]).square().mean(-1))
        prior = .002*(q-init).square().mean(-1) if fingers else 0.
        return image_loss + .26*world_loss + .40*elbow_penalty + .65*elbow_3d + penalty + prior

    if side_ok.any():
        with torch.enable_grad():
            for fingers, steps in [(False,arm_steps),(True,finger_steps)]:
                params = [{'params':[arm], 'lr':.037 if not fingers else .010}]
                if fingers:
                    params.append({'params':[q], 'lr':.06})
                optim = torch.optim.Adam(params)
                for i in range(steps):
                    if i == int(.70*steps):
                        for group in optim.param_groups:
                            group['lr'] *= .35
                    optim.zero_grad()
                    (cost(fingers)*side_ok).sum().backward()
                    optim.step()
                    with torch.no_grad():
                        arm.clamp_(arm_min,arm_max)
                        q.clamp_(lo,hi)

    with torch.no_grad():
        frame,el = chain.apply(arm)
        uv = project(finger_keypoints(q,*frame),camera_k,camera_t)
        err = _norm(uv-uv_target).square().mean(-1).sqrt()
        wrist = _norm(uv[:,:,0]-uv_target[:,:,0])
        tips = _norm(uv[:,:,[4,8,12,16,20]]-uv_target[:,:,[4,8,12,16,20]])
        quality = (err <= .22*scale+1.5) & (wrist <= .32*scale+2) & (tips.median(-1).values<=.30*scale+2)
        ok = side_ok & torch.isfinite(err) & quality & (err <= err0+.35)
        out_pose = poses.clone()
        out_pose[:,chain.columns] = torch.where(ok[...,None],arm,base_arm)
        qout = torch.where(ok[...,None],q,init)
        pixels = torch.where(ok[...,None,None],uv,uv0)
        return dict(poses=out_pose, q_hand=qout, valid=ok, before=err0, after=err,
                    projection=pixels, wrist_error=wrist)


@torch.no_grad()
def smooth_native_sequence(model, poses, betas, trans, camera_k, camera_t, q_hand, valid, hamer_uv,
                           frame_index, identity_epoch, *, batch_size=16):
    """Center-filter only contiguous trusted sides; accept a proposal after native reprojection.

    All inputs are torch tensors and use the fit's original image coordinate system.
    'valid' identifies only successful new fits. No filtering crosses a lost frame or identity cut.
    Returns (poses, q_hand, projections, absolute_rms), in input order.
    """
    if batch_size < 1 or len(poses) != len(frame_index) or identity_epoch.shape != frame_index.shape:
        raise ValueError('Invalid native hand sequence')
    cols = arm_columns(poses.device)
    arm = poses[:,cols]
    cand_arm, cand_q = arm.clone(), q_hand.clone()
    continuous = ((frame_index[2:]-frame_index[1:-1] == 1) & (frame_index[1:-1]-frame_index[:-2] == 1)
                  & (identity_epoch[2:] == identity_epoch[1:-1]) & (identity_epoch[1:-1] == identity_epoch[:-2]))
    trusted = valid.clone()
    trusted.zero_()
    trusted[1:-1] = valid[2:] & valid[:-2] & valid[1:-1] & continuous[:,None]
    # At an abrupt angle-wrap or a very fast movement return the direct solution unchanged.
    trusted[1:-1] &= (arm[2:]-arm[:-2]).abs().amax(-1)<1.
    mask = trusted[1:-1][...,None]
    cand_arm[1:-1] = torch.where(mask,.23*arm[:-2]+.54*arm[1:-1]+.23*arm[2:],arm[1:-1])
    cand_q[1:-1] = torch.where(mask,.23*q_hand[:-2]+.54*q_hand[1:-1]+.23*q_hand[2:],q_hand[1:-1])
    final_pose,final_q = poses.clone(),q_hand.clone()
    all_uv,all_err = [],[]
    for start in range(0,len(poses),batch_size):
        sl = slice(start,start+batch_size)
        original = model.body(poses=poses[sl],betas=betas[sl],trans=trans[sl],skelmesh=False)
        chain = ArmChain(model,original,poses[sl])
        frame0 = model.hand_frame(original)
        frame1,_ = chain.apply(cand_arm[sl])
        base = project(finger_keypoints(q_hand[sl],*frame0),camera_k[sl],camera_t[sl])
        trial = project(finger_keypoints(cand_q[sl],*frame1),camera_k[sl],camera_t[sl])
        goal = hamer_uv[sl]
        size = _norm(goal-goal[:,:,:1]).amax(-1)
        rms0 = _norm(base-goal).square().mean(-1).sqrt()
        rms1 = _norm(trial-goal).square().mean(-1).sqrt()
        wrist0,wrist1 = _norm(base[:,:,0]-goal[:,:,0]), _norm(trial[:,:,0]-goal[:,:,0])
        take = trusted[sl] & (rms1 <= rms0+.5+.012*size) & (wrist1 <= wrist0+1.+.012*size)
        final_pose[sl,cols] = torch.where(take[...,None],cand_arm[sl],arm[sl])
        final_q[sl] = torch.where(take[...,None],cand_q[sl],q_hand[sl])
        all_uv.append(torch.where(take[...,None,None],trial,base))
        all_err.append(torch.where(take,rms1,rms0))
    if not all_uv:
        return final_pose,final_q,hamer_uv.clone(),poses.new_empty((0,2))
    return final_pose,final_q,torch.cat(all_uv),torch.cat(all_err)
