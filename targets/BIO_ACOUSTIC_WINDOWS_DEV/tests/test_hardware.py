import unittest
from bioacoustic.hardware import configure_device, choose_cpu_profile, GIB, InferenceGate
import threading
from bioacoustic.camera_utils import recovery_camera_profiles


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

    def test_memory_tiers(self):
        for total, free, commit, name in [(4,2,5,"ultralite"),(8,3,8,"lite"),
                                           (16,8,10,"balanced"),(32,20,24,"performance"),
                                           (32,20,1,"ultralite")]:
            self.assertEqual(choose_cpu_profile(dict(total_ram=total*GIB,
                available_ram=free*GIB,available_commit=commit*GIB)), name)

    def test_camera_auto_and_manual(self):
        original=sample()
        original["platform"]="windows"
        original["camera"].update(height=720, backend="msmf", fourcc="MJPG", auto_recover=True)
        cfg,_=configure_device(original,"cpu",memory={},cpu_profile="ultralite")
        self.assertEqual((cfg["camera"]["width"],cfg["camera"]["height"]), (640,480))
        self.assertEqual(cfg["camera"]["backend"],"dshow")
        self.assertEqual(cfg["detector"]["imgsz"],256)
        self.assertTrue(cfg["inference"]["serial_inference"])
        self.assertTrue(any(p["width"]==1280 for p in recovery_camera_profiles(cfg["camera"])))
        original["camera"]["auto_recover"]=False
        manual,_=configure_device(original,"cpu",memory={})
        self.assertEqual(manual["camera"],original["camera"])

    def test_gate_stop_and_exception(self):
        gate=InferenceGate()
        stop=threading.Event()
        with self.assertRaises(ValueError):
            with gate.hold(stop) as admitted:
                self.assertTrue(admitted)
                raise ValueError("example")
        with gate.hold(stop) as admitted:
            self.assertTrue(admitted)
            cancelled=threading.Event()
            cancelled.set()
            with gate.hold(cancelled) as allowed:
                self.assertFalse(allowed)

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
