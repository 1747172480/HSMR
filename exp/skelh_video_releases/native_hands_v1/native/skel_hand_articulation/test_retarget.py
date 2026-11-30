"""CPU checks for the HaMeR-to-SKEL coordinate and control conversion."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .model import DOF_COUNT, DOF_NAMES, hash_file
from .retarget import AXES_AND_SIGNS, LEGACY_FORMAT, REFLECTION, load_verified_hamer, retarget_rotations


class RetargetTests(unittest.TestCase):
    def setUp(self):
        right = Rotation.from_rotvec(np.linspace(-.45, .36, 45).reshape(15, 3)).as_matrix()
        self.basis = np.stack((REFLECTION @ right @ REFLECTION, right))
        self.signs = np.array([-1, 1])

    def rotations(self, q):
        right = self.basis[1]
        euler = np.zeros((15, 3))
        k = 0
        for joint, controls in enumerate(AXES_AND_SIGNS):
            for axis, sign in controls:
                euler[joint, axis] = q[k] * sign
                k += 1
        r = right @ Rotation.from_euler("XYZ", euler).as_matrix() @ right.transpose(0, 2, 1)
        return np.broadcast_to(r, (1, 2, 15, 3, 3)).copy()

    def convert(self, raw, valid=None):
        return retarget_rotations(raw, np.ones(raw.shape[:2], bool) if valid is None else valid,
                                  self.basis, self.signs)

    def test_identity(self):
        res = self.convert(self.rotations(np.zeros(DOF_COUNT)))
        self.assertTrue(res.valid.all())
        np.testing.assert_allclose(res.angles, 0, atol=1e-7)

    def test_known_flexion_spreading_and_mirror_after_fp16(self):
        expected = np.linspace(-.2, .45, DOF_COUNT)
        expected[DOF_NAMES.index("index_pip.flexion_extension")] = .9
        res = self.convert(self.rotations(expected).astype(np.float16))
        self.assertTrue(res.valid.all())
        np.testing.assert_allclose(res.angles, np.tile(expected, (1, 2, 1)), atol=.0007)

    def test_invalid_inputs_are_isolated_by_side(self):
        raw = self.rotations(np.full(DOF_COUNT, .4)).repeat(4, axis=0)
        raw[0, 0, 0] = np.nan
        raw[1, 1, 0] = REFLECTION
        raw[2, 0, 1] = np.diag([2, 1, 1])
        valid = np.ones((4, 2), bool)
        valid[3, 1] = False
        res = self.convert(raw, valid)
        self.assertEqual([res.reason[0, 0], res.reason[1, 1], res.reason[2, 0], res.reason[3, 1]],
                         ["rotation_nonfinite", "rotation_invalid", "rotation_invalid", "source_invalid"])
        self.assertTrue(np.all(res.angles[~res.valid] == 0))
        np.testing.assert_allclose(res.angles[res.valid], .4, atol=1e-6)

    def test_high_rotation_on_locked_axis_is_rejected(self):
        raw = self.rotations(np.zeros(DOF_COUNT))
        basis = self.basis[1, 1]
        raw[0, 1, 1] = basis @ Rotation.from_euler("Y", np.pi / 2).as_matrix() @ basis.T
        res = self.convert(raw)
        self.assertEqual(res.reason[0].tolist(), ["ok", "unsupported_axes"])
        self.assertGreater(res.max_residual_rad[0, 1], 1.5)
        self.assertTrue(np.all(res.angles[0, 1] == 0))

    def test_wrong_shape_or_source_basis_is_rejected(self):
        with self.assertRaises(ValueError):
            self.convert(np.empty((2, 15, 3, 3)))
        with self.assertRaises(ValueError):
            retarget_rotations(self.rotations(np.zeros(DOF_COUNT)), [[True, True]],
                               np.zeros((2, 15, 3, 3)), self.signs)

    def fixture(self):
        folder = Path(self.enter_tempdir())
        video, cache = folder / "input.mp4", folder / "hand.npz"
        video.write_bytes(b"source-video-fixture")
        raw = self.rotations(np.full(DOF_COUNT, .25)).repeat(4, axis=0)
        fields = dict(format_version=LEGACY_FORMAT, source_video=str(video), fps=30,
                      width=720, height=1280, is_right=[0, 1], frame_index=np.arange(4),
                      hand_pose=raw, valid=np.ones((4, 2), bool), raw_valid=np.ones((4, 2), bool),
                      processed=np.ones((4, 2), bool), interpolated=np.zeros((4, 2), bool),
                      confidence=np.ones((4, 2), np.float32))
        manifest, done = folder / "run.json", folder / "done.json"
        manifest.write_text(json.dumps({"source": str(video), "normalized_sha256": hash_file(video),
                                        "frames": 4, "fps": 30}))
        return video, cache, manifest, done, fields

    def enter_tempdir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def saved_cache(self, video, cache, manifest, done, fields):
        np.savez(cache, **fields)
        done.write_text(json.dumps({"command": ["extract", "--video", str(video), "--out", str(cache),
                                                "--fps", "30"],
                                    "validation": {"frames": 4},
                                    "outputs": {str(cache): {"bytes": cache.stat().st_size,
                                                             "sha256": hash_file(cache)}}}))
        return (cache, video, manifest, done)

    def load_fixture(self, paths):
        return load_verified_hamer(*paths, np.array([True, True, True, False]), 30,
                                   (720, 1280), self.basis, self.signs, min_confidence=.3)

    def test_missing_interpolated_and_low_confidence_are_not_replaced(self):
        video, cache, manifest, done, fields = self.fixture()
        fields["interpolated"][1, 1] = True
        fields["raw_valid"][1, 1] = False
        fields["confidence"][2, 0] = .1
        result = self.load_fixture(self.saved_cache(video, cache, manifest, done, fields))
        self.assertEqual(result.reason.tolist(), [["ok", "ok"], ["ok", "interpolated"],
                                                  ["low_confidence", "ok"], ["target_missing", "target_missing"]])
        self.assertTrue(np.all(result.angles[~result.valid] == 0))

    def test_changed_source_or_cache_digest_is_rejected(self):
        video, cache, manifest, done, fields = self.fixture()
        paths = self.saved_cache(video, cache, manifest, done, fields)
        original = video.read_bytes()
        video.write_bytes(b"different video")
        with self.assertRaisesRegex(ValueError, "run manifest"):
            self.load_fixture(paths)
        video.write_bytes(original)
        cache.write_bytes(cache.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "completed step"):
            self.load_fixture(paths)

    def test_mismatched_timeline_dimensions_and_hand_order_are_rejected(self):
        video, cache, manifest, done, fields = self.fixture()
        for key, value in (("frame_index", [0, 2, 1, 3]), ("is_right", [1, 0]), ("fps", 29.97),
                           ("width", 800), ("hand_pose", fields["hand_pose"][:-1]),
                           ("source_video", str(video.with_name("other.mp4")))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load_fixture(self.saved_cache(video, cache, manifest, done, fields | {key: value}))


if __name__ == "__main__":
    unittest.main()
