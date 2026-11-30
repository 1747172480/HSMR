"""Opt-in SKEL extension with shape-dependent fingers and original bone meshes."""

import hashlib
import json
import pickle
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy import sparse
from scipy.spatial import cKDTree
from skel.skel_model import SKELOutput
from torch import nn

from skel_h.anatomy import HAND_JOINT_MANIFEST_V1 as MANIFEST


SIDES = ("left", "right")
WRISTS = tuple(MANIFEST.layout_for_side(side).wrist_transform_index for side in SIDES)
PARENTS = tuple(j.parent_local_index for j in MANIFEST.templates)
DOF_NAMES = MANIFEST.anatomical_parameter_order_per_side
DOF_COUNT = MANIFEST.anatomical_dof_count_per_side
DISTAL = (2, 5, 8, 11, 14)
COCO_DIGITS = (4, 0, 1, 3, 2)


@dataclass
class ArticulatedSKELOutput(SKELOutput):
    hand_joints: Optional[torch.Tensor] = None
    hand_rotations: Optional[torch.Tensor] = None

    @classmethod
    def from_body(cls, body, hand_joints, hand_rotations):
        body_fields = {field.name: getattr(body, field.name) for field in fields(SKELOutput)}
        result = cls(**body_fields, hand_joints=hand_joints, hand_rotations=hand_rotations)
        # HSMR's wrapper can attach body-only metadata outside the base dataclass.
        vars(result).update({key: value for key, value in vars(body).items() if key not in vars(result)})
        return result


def dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def hash_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def load_audited_teacher(skel_path, teacher_path, audit_path, gender):
    report = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    native_id = f"skel_{gender}_1_1_1"
    teacher_id = f"smplh_{gender}_official"
    if not any(row["first"] == native_id and row["second"] == teacher_id
               and row["mode"] == "direct_index_semantic" and row["status"] == "PASS_DIRECT_INDEX"
               for row in report["comparisons"]):
        raise ValueError("A passing direct-index semantic audit is required")
    assets = {row["id"]: row for row in report["assets"]}
    for path, asset_id in ((skel_path, native_id), (teacher_path, teacher_id)):
        row = assets[asset_id]
        if row["status"] != "PASS_ASSET" or hash_file(path) != row["sha256"]:
            raise ValueError(f"Asset does not match the passing audit: {path}")
    # Only the user's pre-existing official files named in the audit may be loaded.
    verified = {}
    for name, path in (("skel", skel_path), ("teacher", teacher_path)):
        with Path(path).open("rb") as stream:
            verified[name] = pickle.load(stream, encoding="latin1")
    return verified


def validate_teacher(native, teacher):
    if not np.array_equal(native["skin_template_f"], teacher["f"]):
        raise ValueError("SKEL and SMPL-H do not share the exact skin face indexing")
    v = len(native["skin_template_v"])
    regressor = dense(teacher["J_regressor"])
    weights = dense(teacher["weights"])
    tree = np.asarray(teacher["kintree_table"])
    if (regressor.shape != (52, v) or weights.shape != (v, 52)
            or tree.shape != (2, 52) or not np.array_equal(tree[1], np.arange(52))):
        raise ValueError("Unexpected SMPL-H tensor or joint layout")
    if not np.isfinite(regressor).all() or not np.isfinite(weights).all() or np.any(weights < -1e-7):
        raise ValueError("Invalid SMPL-H joint regressor or skin weights")
    native_weights = dense(native["skin_weights"])
    if native_weights.shape != (v, 24) or not np.isfinite(native_weights).all():
        raise ValueError("Invalid SKEL skin weights")
    regressors, blend_weights = [], []
    for wrist_id, (start, parent_id) in zip(WRISTS, ((22, 20), (37, 21))):
        parents = [parent_id if parent is None else start + parent for parent in PARENTS]
        if not np.array_equal(tree[0, start:start + 15], parents):
            raise ValueError("SMPL-H joint tree differs from the SKEL-H slot order")
        regressors.append(regressor[start:start + 15])
        # Reallocate only part of this wrist's contribution, preserving the original seam.
        weighted = weights[:, start:start + 15].clip(min=0) * native_weights[:, wrist_id:wrist_id + 1]
        if (np.any(weighted < -1e-7) or not np.all(weighted.sum(axis=0) > 0)
                or np.any(weights[:, start:start + 15].sum(axis=1) > 1.0001)):
            raise ValueError("Finger weights are not a valid subdivision of the wrist weights")
        blend_weights.append(weighted.clip(min=0))
    return np.array(regressors, np.float32), np.array(blend_weights, np.float32)


def unit(vector):
    length = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    if torch.any(length < 1e-8):
        raise ValueError("Degenerate neutral finger geometry")
    return vector / length


def hand_basis(joints, wrists):
    fingers = joints.reshape(*joints.shape[:2], 5, 3, 3)
    segments = torch.diff(fingers, dim=-2)
    z = unit(torch.cat((segments, segments[..., -1:, :]), dim=-2))
    hand_forward = joints[:, :, 3] - wrists
    hand_across = joints[:, :, 0] - joints[:, :, 6]
    palm_dorsal = unit(torch.linalg.cross(hand_across, hand_forward))
    palm_dorsal = palm_dorsal * joints.new_tensor([1, -1])[None, :, None]
    thumb_forward = joints[:, :, 14] - joints[:, :, 12]
    toward_index = joints[:, :, 0] - joints[:, :, 12]
    thumb_dorsal = unit(torch.linalg.cross(thumb_forward, toward_index))
    thumb_dorsal = torch.where((thumb_dorsal * palm_dorsal).sum(-1, keepdim=True) < 0,
                               -thumb_dorsal, thumb_dorsal)
    hints = torch.cat((palm_dorsal.unsqueeze(-2).expand(-1, -1, 4, -1),
                       thumb_dorsal.unsqueeze(-2)), dim=-2).unsqueeze(-2)
    x = unit(torch.linalg.cross(hints.expand_as(z), z))
    y = torch.linalg.cross(z, x)
    return torch.stack((x, y, z), dim=-1).reshape(*joints.shape[:-1], 3, 3)


def axis_rotation(theta, axis):
    c, s = theta.cos(), theta.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    rows = {
        "local_x": (one, zero, zero, zero, c, -s, zero, s, c),
        "local_y": (c, zero, s, zero, one, zero, -s, zero, c),
        "local_z": (c, -s, zero, s, c, zero, zero, zero, one),
    }[axis]
    return torch.stack(rows, dim=-1).reshape(*theta.shape, 3, 3)


def rotate(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def lateral_sign(joints, basis):
    radial = joints[:, :, 0] - joints[:, :, 6]
    return torch.where((basis[:, :, 3, :, 0] * radial).sum(-1) >= 0, 1., -1.)


def finger_fk(q_hand, joints, wrist_rest, wrist_position, wrist_rotation):
    """Return the joint frames and their shift from a wrist-only pose."""
    basis = hand_basis(joints, wrist_rest)
    rigid_pos = wrist_position.unsqueeze(2) + rotate(wrist_rotation.unsqueeze(2), joints - wrist_rest.unsqueeze(2))
    # Mirroring a right-handed local basis reverses the y/z rotation angles, not flexion.
    side_sign = lateral_sign(joints, basis)
    rots = []
    shifts = []
    identity = torch.eye(3, dtype=joints.dtype, device=joints.device)
    cursor = 0
    for i, template in enumerate(MANIFEST.templates):
        delta = identity
        for dof in template.dofs:
            theta = q_hand[..., cursor] * dof.axis_sign
            if dof.axis != "local_x":
                theta = theta * side_sign
            delta = delta @ axis_rotation(theta, dof.axis)
            cursor += 1
        local = basis[:, :, i]
        parent = template.parent_local_index
        if parent is None:
            parent_r = wrist_rotation
            shifts.append(torch.zeros_like(wrist_position))
        else:
            parent_r = rots[parent]
            shifts.append(shifts[parent] + rotate(parent_r - wrist_rotation, joints[:, :, i] - joints[:, :, parent]))
        rots.append(parent_r @ (identity + local @ (delta - identity) @ local.transpose(-1, -2)))
    return rigid_pos, torch.stack(shifts, dim=2), torch.stack(rots, dim=2), basis


def finger_keypoints(q_hand, joints, tips, wrist_rest, wrist_position, wrist_rotation):
    """Wrist plus four points per digit in COCO-WholeBody hand order."""
    rest_position, shift, rot, _ = finger_fk(q_hand, joints, wrist_rest, wrist_position, wrist_rotation)
    j = rest_position + shift
    endpoints = j[:, :, DISTAL] + rotate(rot[:, :, DISTAL], tips - joints[:, :, DISTAL])
    digits = torch.cat((j.reshape(*j.shape[:2], 5, 3, 3), endpoints.unsqueeze(-2)), dim=-2)
    return torch.cat((wrist_position.unsqueeze(2), digits[:, :, COCO_DIGITS].reshape(*j.shape[:2], 20, 3)), dim=2)


def contact_pivots(groups, selected, directions):
    """Locate each hinge at the original bone ends, not the skin-regressed center."""
    clouds = [np.unique(np.round(group, 6), axis=0) for group in groups]
    stationary = sorted(set(range(len(groups))) - set(selected.tolist()))
    joint_centers, roots = [], []
    for i, parent in enumerate(PARENTS):
        child = clouds[selected[i]]
        axis = directions[i] / np.linalg.norm(directions[i])
        along = (child - child.mean(axis=0)) @ axis
        cap = child[along <= along.min() + min(.008, np.ptp(along) * .32)]
        candidates = stationary if parent is None else [selected[parent]]
        best = None
        for candidate in candidates:
            upper = clouds[candidate]
            distances, near = cKDTree(upper).query(cap)
            # The closest few percent of the cap distinguish nearby carpal/metacarpal bones.
            take = distances <= distances.min() + .002
            score = float(np.quantile(distances, .1))
            if best is None or score < best[0]:
                best = (score, (cap[take] + upper[near[take]]).mean(axis=0) * .5, candidate)
        if best[0] > .008:
            raise ValueError(f"No nearby articular surface for finger joint {i}")
        joint_centers.append(best[1])
        if parent is None and i < 12:
            roots.append(best[2])
    if len(set(roots)) != 4:
        raise ValueError("Two proximal phalanges matched the same metacarpal")
    return np.stack(joint_centers)


def assign_bones(native, neutral, hand_joints):
    """Match distinct original phalanx meshes, with a distance and ambiguity gate."""
    vertices = np.asarray(native["skel_template_v"])
    faces = np.asarray(native["skel_template_f"])
    rigid = dense(native["skel_weights_rigid"])
    owners = rigid.argmax(axis=1)
    bones = dense(native["skel_weights"])
    result = np.full(len(vertices), -1, dtype=np.int64)
    pivots = []
    for side, wrist in enumerate(WRISTS):
        ids = np.flatnonzero(owners == wrist)
        at_wrist = owners[faces] == wrist
        if np.any(at_wrist.any(axis=1) & ~at_wrist.all(axis=1)):
            raise ValueError("A hand bone shares faces with another SKEL segment")
        if not (len(ids) and np.allclose(bones[ids, wrist], 1, atol=1e-6)
                and np.allclose(bones[ids].sum(axis=1), 1, atol=1e-6)):
            raise ValueError("Original hand-bone vertices are not exclusively wrist-bound")
        # SKEL stores duplicated triangle vertices. Weld for component discovery only.
        unique, inv = np.unique(np.rint(vertices[ids] / 1e-6), axis=0, return_inverse=True)
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[ids] = inv
        f = remap[faces[at_wrist.all(axis=1)]]
        graph = sparse.csr_matrix((np.ones(f.size), (f.ravel(), f[:, [1, 2, 0]].ravel())),
                                  shape=(len(unique), len(unique)))
        count, components = sparse.csgraph.connected_components(graph, directed=False)
        if count != 27:
            raise ValueError(f"Expected 27 original hand-bone components, got {count}")
        groups = [ids[components[inv] == i] for i in range(count)]
        centers = np.array([neutral[group].mean(axis=0) for group in groups])
        j = hand_joints[side].reshape(5, 3, 3)
        tip = j[:, 2:3] + 0.73 * (j[:, 2:3] - j[:, 1:2])
        directions = np.concatenate((j[:, 1:], tip), axis=1) - j
        midpoint = (j + .5 * directions).reshape(15, 3)
        distances = np.linalg.norm(midpoint[:, None] - centers, axis=-1)
        choice = distances.argmin(axis=1)
        nearest = distances[np.arange(15), choice]
        gap = np.partition(distances, 1, axis=1)[:, 1] - nearest
        if (len(set(choice.tolist())) != 15 or np.any(gap < .004)
                or np.any(nearest > 0.8 * np.linalg.norm(directions, axis=-1).ravel())):
            raise ValueError("Finger bone assignments are ambiguous; do not guess")
        for i, group in enumerate(choice):
            result[groups[group]] = side * 15 + i
        pivots.append(contact_pivots([neutral[group] for group in groups], choice, directions.reshape(15, 3)))
    return result, np.stack(pivots)


def parent_offsets(joints, parents):
    return torch.cat((joints[:, :1], joints[:, 1:] - joints[:, parents]), dim=1)


class ArticulatedSKEL(nn.Module):
    """Preserve the base SKEL call; optional q_hand[B, left/right, 21] is in radians."""

    def __init__(self, body, native, teacher):
        super().__init__()
        self.body = body
        regressor, weights = validate_teacher(native, teacher)
        body_template = body.skin_template_v
        if not np.array_equal(body_template.detach().cpu().numpy(), np.asarray(native["skin_template_v"], dtype=np.float32)):
            raise ValueError("Loaded SKEL body does not match the audited skin template")

        def tensor(values):
            return torch.as_tensor(values, dtype=body_template.dtype, device=body_template.device)

        self.register_buffer("finger_regressor", tensor(regressor), persistent=False)
        for side, w in enumerate(weights):
            ids = np.flatnonzero(w.sum(axis=1) > 0)
            self.register_buffer(f"skin_ids_{side}", torch.as_tensor(ids, device=body_template.device), persistent=False)
            self.register_buffer(f"skin_weights_{side}", tensor(w[ids]), persistent=False)
        with torch.no_grad():
            neutral = body(poses=body_template.new_zeros((1, 46)), betas=body_template.new_zeros((1, 10)),
                           trans=body_template.new_zeros((1, 3)), skelmesh=True)
        joints = torch.einsum("sjv,bvc->bsjc", self.finger_regressor, neutral.v_shaped)
        owner, pivots = assign_bones(native, neutral.skel_verts[0].cpu().numpy(), joints[0].cpu().numpy())
        rest = neutral.joints_tpose
        offsets = parent_offsets(rest, body.parent)
        basis = body.compute_bone_orientation(rest, offsets)[:, WRISTS]
        scale = body.compute_bone_scale(offsets, neutral.v_shaped, body_template[None], False)[:, WRISTS]
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid neutral SKEL wrist scale")
        # Store centers in the same unscaled local coordinates as the original hand bones.
        local = rotate(basis.transpose(-1, -2).unsqueeze(2), tensor(pivots)[None] - rest[:, WRISTS, None])
        self.register_buffer("bone_pivots_local", (local / scale.unsqueeze(2))[0], persistent=False)
        points = neutral.skel_verts[0].detach().cpu().numpy()
        tips = []
        for side in range(2):
            side_tips = []
            for slot in DISTAL:
                cloud = np.unique(np.round(points[owner == side * 15 + slot], 6), axis=0)
                axis = pivots[side, slot] - pivots[side, slot - 1]
                along = (cloud - pivots[side, slot]) @ axis
                side_tips.append(cloud[along >= np.percentile(along, 90)].mean(axis=0))
            tips.append(side_tips)
        local_tips = rotate(basis.transpose(-1, -2).unsqueeze(2), tensor(np.array(tips))[None] - rest[:, WRISTS, None])
        self.register_buffer("bone_tips_local", (local_tips / scale.unsqueeze(2))[0], persistent=False)
        ids = np.flatnonzero(owner >= 0)
        self.register_buffer("bone_ids", torch.as_tensor(ids, device=body_template.device), persistent=False)
        self.register_buffer("bone_fingers", torch.as_tensor(owner[ids], device=body_template.device), persistent=False)
        wrists, _, joints = self.wrist_rest_geometry(neutral)
        signs = lateral_sign(joints, hand_basis(joints, wrists))[0]
        self.register_buffer("neutral_lateral_signs", signs, persistent=False)

    @classmethod
    def from_audited_assets(cls, *, gender, skel_dir, smplh_path, audit_path):
        from skel.skel_model import SKEL

        native_path = Path(skel_dir) / f"skel_{gender}.pkl"
        assets = load_audited_teacher(native_path, smplh_path, audit_path, gender)
        return cls(SKEL(gender=gender, model_path=str(skel_dir)), assets["skel"], assets["teacher"])

    def wrist_rest_geometry(self, body):
        rest = body.joints_tpose
        offsets = parent_offsets(rest, self.body.parent)
        wrist_basis = self.body.compute_bone_orientation(rest, offsets)[:, WRISTS]
        scale = self.body.compute_bone_scale(
            offsets, body.v_shaped, self.body.skin_template_v[None], False,
        )[:, WRISTS]
        wrist_rest = rest[:, WRISTS]
        joints = wrist_rest.unsqueeze(2) + rotate(wrist_basis.unsqueeze(2), self.bone_pivots_local * scale.unsqueeze(2))
        return wrist_rest, wrist_basis, joints

    def hand_frame(self, body):
        rest = body.joints_tpose
        offsets = parent_offsets(rest, self.body.parent)
        b = self.body.compute_bone_orientation(rest, offsets)[:, WRISTS]
        scale = self.body.compute_bone_scale(
            offsets, body.v_shaped, self.body.skin_template_v[None], False,
        )[:, WRISTS, None]
        wrist = rest[:, WRISTS]
        def to_model(points):
            return wrist.unsqueeze(2) + rotate(b.unsqueeze(2), points * scale)
        positions = getattr(body, "joints_backup", body.joints)[:, WRISTS]
        return (to_model(self.bone_pivots_local), to_model(self.bone_tips_local), wrist,
                positions, body.joints_ori[:, WRISTS] @ b.transpose(-1, -2))

    def forward(self, poses, betas, trans, *, q_hand=None, skelmesh=True):
        if q_hand is not None and (q_hand.shape != (len(poses), 2, DOF_COUNT) or q_hand.device != poses.device
                                   or q_hand.dtype != poses.dtype or not torch.isfinite(q_hand).all()):
            raise ValueError("q_hand must be finite (B, 2, 21), same device and dtype as poses")
        body = self.body(poses=poses, betas=betas, trans=trans, skelmesh=skelmesh)
        if q_hand is None:
            return body
        body_joints = getattr(body, "joints_backup", body.joints)
        wrist_p = body_joints[:, WRISTS]
        wrist_rest, rest_r, j = self.wrist_rest_geometry(body)
        wrist_r = body.joints_ori[:, WRISTS] @ rest_r.transpose(-1, -2)
        rigid_p, shift, r, basis = finger_fk(q_hand, j, wrist_rest, wrist_p, wrist_r)
        skin = body.skin_verts
        pre_skin = body.v_shaped + body.pose_offsets
        for side in range(2):
            ids = getattr(self, f"skin_ids_{side}")
            weights = getattr(self, f"skin_weights_{side}")
            x = pre_skin[:, ids, None, :] - j[:, side, None, :, :]
            # Add only the difference between each finger and its original wrist owner.
            dr = r[:, side] - wrist_r[:, side, None]
            delta = rotate(dr[:, None], x) + shift[:, side, None]
            skin = skin.index_add(1, ids, (delta * weights[None, :, :, None]).sum(dim=2))
        body.skin_verts = skin
        if skelmesh:
            ids, indices = self.bone_ids, self.bone_fingers
            side = indices // 15
            direction = body.skel_verts[:, ids] - rigid_p.flatten(1, 2)[:, indices]
            new_r = r.flatten(1, 2)[:, indices]
            old_r = wrist_r[:, side]
            correction = (new_r - old_r) @ old_r.transpose(-1, -2)
            body.skel_verts = body.skel_verts.index_add(
                1, ids, rotate(correction, direction) + shift.flatten(1, 2)[:, indices]
            )
        return ArticulatedSKELOutput.from_body(body, rigid_p + shift, r @ basis)
