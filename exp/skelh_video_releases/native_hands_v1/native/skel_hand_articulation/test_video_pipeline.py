import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .video_pipeline import digest, open_run, prepare_input, probe_media, run_stage


@unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "FFmpeg is required")
class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def clip(self, variable=False):
        source = self.root / "raw.mp4"
        filter_args = ["-vf", "select='eq(mod(n,3),0)+eq(mod(n,7),0)'", "-vsync", "vfr"] if variable else []
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=64x96:rate=24:duration=1.5", *filter_args,
                        "-threads", "1", "-c:v", "libx264", str(source)], check=True)
        return source

    def test_cfr_prepares_verified_timeline_and_resumes(self):
        source, run = self.clip(), self.root / "new"
        with open_run(run, False):
            data = prepare_input(source, run)
        self.assertEqual((data["frames"], data["fps"], data["width"], data["height"]), (45, 30, 64, 96))
        self.assertEqual(data["input_sha256"], digest(source))
        with open_run(run, True):
            self.assertEqual(prepare_input(source, run, True), data)

    def test_vfr_is_normalized(self):
        source, run = self.clip(variable=True), self.root / "new"
        original = probe_media(source)
        self.assertNotEqual(original["avg_frame_rate"], original["r_frame_rate"])
        with open_run(run, False):
            data = prepare_input(source, run)
        self.assertGreater(data["frames"], int(original["nb_frames"]))
        standard = probe_media(Path(data["source"]))
        self.assertEqual(standard["avg_frame_rate"], "30/1")
        self.assertEqual(standard["r_frame_rate"], "30/1")

    def test_run_is_not_overwritten_and_tampered_source_is_rejected(self):
        source, run = self.clip(), self.root / "new"
        with open_run(run, False):
            data = prepare_input(source, run)
            with self.assertRaises(BlockingIOError), open_run(run, True):
                self.fail("Concurrent resume obtained the run lock")
        with self.assertRaises(FileExistsError), open_run(run, False):
            self.fail("Existing run was overwritten")
        with source.open("ab") as handle:
            handle.write(b"changed")
        with open_run(run, True), self.assertRaisesRegex(RuntimeError, "changed"):
            prepare_input(source, run, True)
        self.assertEqual(digest(data["source"]), data["normalized_sha256"])


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.output = self.root / "input", self.root / "out"
        self.source.write_text("pinned input")
        (self.root / "state").mkdir()
        (self.root / "logs").mkdir()
        self.lock = (self.root / ".controller.lock").open("w")
        self.addCleanup(self.lock.close)

    def stage(self, child=None, preflight=lambda: None):
        child = child or "from pathlib import Path; Path('out').write_text('verified')"
        run_stage(self.root, "step", [sys.executable, "-c", child], [self.output], [self.source],
                  lambda: {"verified": self.output.read_text() == "verified"},
                  cwd=self.root, env=None, lock_fd=self.lock.fileno(), preflight=preflight)

    def test_failure_preserves_prior_stage_and_never_accepts_partial(self):
        with self.assertRaisesRegex(RuntimeError, "exit 7"):
            self.stage("from pathlib import Path; Path('out').write_text('partial'); raise SystemExit(7)")
        self.assertFalse((self.root / "state/step_DONE.json").exists())
        with self.assertRaisesRegex(RuntimeError, "partial"):
            self.stage()
        self.assertEqual(self.output.read_text(), "partial")

    def test_resource_rejection_and_safe_reuse(self):
        def no_gpu():
            raise RuntimeError("no memory")
        with self.assertRaisesRegex(RuntimeError, "no memory"):
            self.stage(preflight=no_gpu)
        self.assertFalse(self.output.exists())
        self.stage()
        self.stage(preflight=no_gpu)
        self.source.write_text("different")
        with self.assertRaisesRegex(RuntimeError, "has changed"):
            self.stage()

    def test_cache_tampering_is_rejected(self):
        self.stage()
        self.output.write_text("tampered")
        with self.assertRaisesRegex(RuntimeError, "has changed"):
            self.stage()


if __name__ == "__main__":
    unittest.main()
