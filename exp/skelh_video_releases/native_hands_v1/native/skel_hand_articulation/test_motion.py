import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .model import DOF_COUNT, DOF_NAMES
from .motion import frame_cameras
from .render_video import iter_vertices, load_motion
from .video_pipeline import MOTION_SCHEMA


class MotionTests(unittest.TestCase):
    def data(self):
        data = {k: np.zeros(s, np.float32)
                for k, s in {"poses": (3, 46), "betas": (3, 10), "trans": (3, 3),
                             "camera_k": (3, 4), "camera_t": (3, 3), "q_hand": (3, 2, DOF_COUNT),
                             "hand_before_px": (3, 2), "hand_after_px": (3, 2)}.items()}
        data["camera_k"][:, :2] = 5000
        data["camera_t"][:, 2] = 5
        data["target_valid"] = np.array([True, False, True])
        data["hand_valid"] = np.array([[True, False], [False, False], [False, True]])
        data["q_hand"][data["hand_valid"]] = .5
        data["hand_reason"] = np.where(data["hand_valid"], "ok", "fallback")
        data["frame_index"] = np.arange(3)
        data["metadata_json"] = np.array(json.dumps({"schema": MOTION_SCHEMA, "fps": 30, "source_frames": 3,
                                                    "hand_dofs": list(DOF_NAMES), "hand_sides": ["left", "right"]}))
        return data

    def test_archive_and_batch_replay_preserve_weights_and_skip_targets(self):
        data = self.data()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "motion.npz"
            np.savez_compressed(path, **data)
            meta, decoded = load_motion(path)
        self.assertEqual(meta["source_frames"], 3)
        for key in ("poses", "betas", "camera_k", "camera_t", "q_hand"):
            np.testing.assert_array_equal(data[key], decoded[key])
        calls = []
        def model(poses, betas, trans, *, q_hand):
            calls.append(q_hand)
            return SimpleNamespace(skel_verts=poses[:, None, :3])
        replay = list(iter_vertices(model, decoded, "cpu", 3))
        self.assertIsNone(replay[1])
        torch.testing.assert_close(calls[0], torch.from_numpy(data["q_hand"][[0, 2]]))

    def test_rejects_manomesh_and_nonzero_fallback_parameters(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "motion.npz"
            data = self.data()
            np.savez_compressed(path, **data, mano_verts=np.zeros((778, 3)))
            with self.assertRaisesRegex(ValueError, "schema"):
                load_motion(path)
            data["q_hand"][1, 1] = .1
            np.savez_compressed(path, **data)
            with self.assertRaisesRegex(ValueError, "mask"):
                load_motion(path)

    def test_original_body_camera_resizes_without_changing_3d_translation(self):
        pose = np.zeros((1, 46))
        row = {"poses": pose, "betas": np.zeros((1, 10)), "cam_t": np.array([[.13, .07, 7.]]),
               "bbx_cs": np.array([[275., 450., 128.]]), "wh": [480, 854]}
        body, _, k, t = frame_cameras([row], np.array([True]), (960, 1708))
        np.testing.assert_allclose(body[0], pose[0], rtol=0)
        np.testing.assert_allclose(k[0], [10000, 10000, 480, 854])
        np.testing.assert_allclose(t[0], [.13 + 35*14/5000, .07 + 23*14/5000, 14])


if __name__ == "__main__":
    unittest.main()
