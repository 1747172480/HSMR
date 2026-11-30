import unittest

import torch

from .fit import fit_hands, project, temporal_candidates
from .model import DOF_COUNT, DOF_NAMES, finger_keypoints


class HandFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def synthetic(self):
        right = torch.tensor([[[.055, p, -.018], [.087, p, -.015], [.105, p, -.014]]
                              for p in (.025, .008, -.031, -.011, .039)]).reshape(15, 3)
        right[12:, 0] -= torch.tensor([.028, .026, .021])
        right[12:, 2] += torch.tensor([.006, .007, .009])
        mirror = torch.tensor([-1., 1., 1.])
        joints = torch.stack((right * mirror, right))[None].expand(3, -1, -1, -1)
        tips = joints[:, :, [2, 5, 8, 11, 14]] + torch.tensor([[-.014, 0, 0], [.014, 0, 0]])[None, :, None]
        rest = torch.zeros((3, 2, 3))
        pos = torch.tensor([[-.20, 0, 0], [.20, 0, 0]])[None].expand(3, -1, -1).clone()
        rotation = torch.eye(3).repeat(3, 2, 1, 1)
        frame = (joints, tips, rest, pos, rotation)
        k = torch.tensor([[1000., 1000., 360., 480.]]).expand(3, -1)
        t = torch.tensor([[0., 0., 2.], [0., 0., 3.], [0., 0., 2.]])
        q = torch.zeros((3, 2, DOF_COUNT))
        for digit in ("index", "middle", "little", "ring"):
            q[:, :, DOF_NAMES.index(digit + "_mcp.flexion_extension")] = .7
            q[:, :, DOF_NAMES.index(digit + "_pip.flexion_extension")] = .85
        points3d = finger_keypoints(q, *frame)
        pts = project(points3d, k, t)
        return frame, k, t, q, points3d, pts

    def test_fit_uses_same_wrist_and_camera_at_two_depths(self):
        frame, k, t, q, xyz, pts = self.synthetic()
        result = fit_hands(frame, k, t, pts, torch.ones(3, 2, 21), torch.ones(3, dtype=torch.bool),
                           torch.zeros_like(q), source3d=xyz, source3d_valid=torch.ones(3, 2, dtype=torch.bool))
        self.assertTrue(result.valid.all(), result.reason)
        self.assertTrue(torch.all(result.after < result.before * .45))
        predicted = finger_keypoints(result.angles, *frame)
        torch.testing.assert_close(predicted[..., 0, :], frame[-2])
        torch.testing.assert_close(project(predicted, k, t)[..., 0, :], pts[..., 0, :])

    def test_occlusion_wrong_side_and_missing_target_are_not_filled(self):
        frame, k, t, q, _, pts = self.synthetic()
        pts = pts.clone()
        pts[1] = pts[1].flip(0)
        confidence = torch.ones((3, 2, 21))
        confidence[0, 0, 5:] = 0
        r = fit_hands(frame, k, t, pts, confidence, torch.tensor([True, True, False]), q)
        self.assertEqual(r.reason, [["poor_observation", "ok"], ["wrist_mismatch", "wrist_mismatch"],
                                    ["target_missing", "target_missing"]])
        self.assertEqual(torch.count_nonzero(r.angles[~r.valid]), 0)

    def test_smoothing_respects_missing_and_identity_epoch(self):
        q = torch.arange(6.).square().view(6, 1, 1).expand(-1, 2, DOF_COUNT)
        valid = torch.ones((6, 2), dtype=torch.bool)
        valid[1, 0] = False
        smoothed = temporal_candidates(q, valid, torch.tensor([0, 0, 0, 1, 1, 1]))
        self.assertEqual(smoothed[1, 0, 0], q[1, 0, 0])
        self.assertNotEqual(smoothed[1, 1, 0], q[1, 1, 0])
        torch.testing.assert_close(smoothed[2:4], q[2:4])
        self.assertNotEqual(smoothed[4, 0, 0], q[4, 0, 0])


if __name__ == "__main__":
    unittest.main()
