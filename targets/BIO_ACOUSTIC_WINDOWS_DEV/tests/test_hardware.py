import unittest
from bioacoustic.hardware import configure_device


def sample():
    return {
        "profile": "P10",
        "inference": {"require_cuda": True},
        "camera": {"width": 1280, "target_fps": 30},
        "detector": {"model": "yolo26m-seg.pt", "imgsz": 640, "single_frame_cuda": True},
        "depth": {"enabled": True, "model": "yolo26s-depth.pt", "imgsz": 768,
                  "single_frame_cuda": True, "update_hz": 5,
                  "max_frame_gap_ms": 1200, "require_fresh_depth_for_audio": True},
        "surfaces": {"enabled": True, "model": "yoloe-26s-seg.pt", "imgsz": 640,
                     "single_frame_cuda": True, "update_hz": 1.2, "max_age_s": 2},
        "audio": {"enabled": True},
    }


class HardwareTest(unittest.TestCase):
    def test_auto_cpu(self):
        original = sample()
        cfg, _ = configure_device(original, probe=lambda: (False, "no GPU"))
        self.assertFalse(cfg["inference"]["require_cuda"])
        self.assertEqual(cfg["inference"]["provider_preference"], ["CPUExecutionProvider"])
        for group in ("detector", "depth", "surfaces"):
            self.assertEqual(cfg[group]["device"], "cpu")
            self.assertFalse(cfg[group]["single_frame_cuda"])
            self.assertEqual(cfg[group]["model"], original[group]["model"])
        self.assertEqual(cfg["camera"], original["camera"])
        self.assertEqual(cfg["audio"], original["audio"])
        self.assertEqual(cfg["depth"]["max_frame_gap_ms"], 1200)
        self.assertTrue(cfg["depth"]["require_fresh_depth_for_audio"])
        self.assertEqual(cfg["surfaces"]["max_age_s"], 2)
        self.assertTrue(original["inference"]["require_cuda"])

    def test_auto_cuda_keeps_profile(self):
        original = sample()
        cfg, _ = configure_device(original, probe=lambda: (True, "RTX"))
        self.assertTrue(cfg["inference"]["require_cuda"])
        self.assertEqual(cfg["detector"], original["detector"])
        self.assertEqual(cfg["depth"], original["depth"])
        self.assertEqual(cfg["surfaces"], original["surfaces"])

    def test_cpu_does_not_probe(self):
        def unexpected():
            raise AssertionError("CPU must not probe CUDA")
        cfg, _ = configure_device(sample(), "cpu", unexpected)
        self.assertEqual(cfg["inference"]["runtime_device"], "cpu")

    def test_strict_cuda_rejects_missing_gpu(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA requested"):
            configure_device(sample(), "cuda", lambda: (False, "no GPU"))


if __name__ == "__main__":
    unittest.main()
