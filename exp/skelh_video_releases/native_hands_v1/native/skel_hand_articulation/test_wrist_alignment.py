import unittest

import torch
import numpy as np

from .wrist_alignment import align_wrists, preserve_mask, restore_sides


class WristTest(unittest.TestCase):
    def setUp(self):
        self.idx = [[39, 40, 41, 42], [29, 30, 31, 32]]
        self.pose = torch.zeros(1, 46)
        self.xy = torch.zeros(1, 133, 2)
        self.sc = torch.ones(1, 133)
        for side, (root, wrist, elbow, mid) in enumerate(((91, 9, 7, 100), (112, 10, 8, 121))):
            x = 100. + side * 100
            self.xy[0, [root, wrist, elbow, mid]] = torch.tensor([[x+10, 120], [x+10, 120],
                                                                   [x, 160], [x+10, 100]])

    def project(self, pose):
        q = pose[:, self.idx]
        uv = torch.tensor([[[[100., 120.], [100., 160.]], [[200., 120.], [200., 160.]]]]).clone()
        uv[:, :, 0] += 120 * q[:, :, :2]
        uv[:, :, 1] += 10 * q[:, :, 2:]
        return uv, torch.zeros(1, 2, 2)

    def run_one(self, valid=True, fn=None):
        return align_wrists(self.pose, self.idx, fn or self.project, self.xy, self.sc, torch.tensor([valid]))

    def test_only_verified_side_and_native_pose_columns_change(self):
        self.sc[:, 112] = .1
        q, mask, before, after = self.run_one()
        self.assertEqual(mask.tolist(), [[True, False]])
        self.assertLess(after[0, 0], .2 * before[0, 0])
        self.assertEqual(q.nonzero().tolist(), [[0, 39]])
        self.assertTrue(torch.isnan(after[0, 1]))

    def test_missing_conflict_crossing_and_already_aligned(self):
        torch.testing.assert_close(self.run_one(False)[0], self.pose)
        self.xy[:, 9, 0] += 30
        self.xy[:, 112, 0] = self.xy[:, 10, 0] = 102
        torch.testing.assert_close(self.run_one()[0], self.pose)
        self.setUp()
        self.xy[:, [91, 9, 112, 10], 0] -= 10
        torch.testing.assert_close(self.run_one()[0], self.pose)

    def test_rejects_large_depth_shift_and_changing_elbow(self):
        def bad(p):
            uv, z = self.project(p)
            changed = p[:, self.idx].abs().sum(-1) > 0
            uv[:, :, 1, 1] += 15 * changed
            z[:, :, 0] += .1 * changed
            return uv, z
        torch.testing.assert_close(self.run_one(fn=bad)[0], self.pose)

    def test_preserves_only_the_regressing_hand_and_its_arm(self):
        ok = np.ones((3, 2), dtype=bool)
        new = ok.copy()
        new[0,0] = False
        err = np.ones_like(ok, dtype=float)
        worse = err.copy()
        worse[1,1] = 2
        tips = np.full((3,2), 5)
        tips[2,0] = 2
        mask = preserve_mask(ok, new, err, worse, tips)
        np.testing.assert_equal(mask, [[True,False],[False,True],[True,False]])
        candidate = {"poses":np.ones((3,46))}
        for key in ("q_hand","hand_valid","hand_reason","hand_before_px","hand_after_px"):
            candidate[key] = np.ones((3,2,21) if key == "q_hand" else (3,2))
        baseline = {key:np.zeros_like(x) for key,x in candidate.items()}
        restore_sides(candidate, baseline, mask, self.idx)
        np.testing.assert_equal(candidate["poses"][:,39], ~mask[:,0])
        np.testing.assert_equal(candidate["poses"][:,29], ~mask[:,1])
        np.testing.assert_equal(candidate["poses"][:, :29], 1)
        np.testing.assert_equal(candidate["q_hand"][...,0], ~mask)


if __name__ == "__main__":
    unittest.main()
