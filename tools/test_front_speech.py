"""Kiểm tra cùng quy tắc đọc cảnh báo cho hai bản Python."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


class FrontSpeechTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policies = []
        root = Path(__file__).resolve().parents[1]
        for target in ("BIO_ACOUSTIC_WINDOWS_DEV", "BIO_ACOUSTIC_PI4_DEV"):
            spec = importlib.util.spec_from_file_location(
                target, root / "targets" / target / "bioacoustic" / "narration.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[target] = module
            spec.loader.exec_module(module)
            cls.policies.append((target, module.AlertSpeechPolicy))

    def test_only_front_obstacles_can_speak(self):
        for target, policy_type in self.policies:
            for status, direction, health in (
                ("POSSIBLE_OBSTRUCTION", "LEFT", "READY"),
                ("POSSIBLE_OBSTRUCTION", "RIGHT", "READY"),
                ("POSSIBLE_OBSTRUCTION", "UNKNOWN", "READY"),
                ("PERCEPTION_UNAVAILABLE", "UNKNOWN", "CAMERA_MISSING"),
                ("UNCERTAIN", "UNKNOWN", "DEPTH_STALE"),
                ("POSSIBLE_OBSTRUCTION", "FRONT", "CAMERA_DARK"),
            ):
                with self.subTest(target=target, status=status, direction=direction, health=health):
                    policy = policy_type(front_only=True)
                    observation = SimpleNamespace(status=status, direction=direction, label="wall")
                    self.assertIsNone(policy.candidate(observation, health, 0.0))
                    self.assertIsNone(policy.candidate(observation, health, 60.0))

    def test_front_warning_stays_available_with_stale_depth_and_does_not_spam(self):
        for target, policy_type in self.policies:
            for label in ("wall", "corner of wall", "chair"):
                with self.subTest(target=target, label=label):
                    policy = policy_type(front_only=True)
                    observation = SimpleNamespace(status="POSSIBLE_OBSTRUCTION", direction="FRONT", label=label)
                    self.assertIsNone(policy.candidate(observation, "DEPTH_STALE", 0.0))
                    self.assertTrue(policy.candidate(observation, "DEPTH_STALE", 2.0))
                    self.assertIsNone(policy.candidate(observation, "READY", 2.1))


if __name__ == "__main__":
    unittest.main()
