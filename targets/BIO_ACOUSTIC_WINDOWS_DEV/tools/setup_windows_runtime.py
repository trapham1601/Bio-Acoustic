"""Cài môi trường chạy Windows phù hợp với phần cứng đã phát hiện."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import subprocess
import sys

PYPI = "https://pypi.org/simple"
ROOT = Path(__file__).resolve().parent.parent


def has_nvidia():
    candidates = [shutil.which("nvidia-smi"),
                  str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"),
                  str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) /
                      "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")]
    for exe in dict.fromkeys(x for x in candidates if x):
        try:
            result = subprocess.run([exe, "-L"], capture_output=True, text=True,
                                    timeout=10, check=False)
            if result.returncode == 0 and "GPU " in result.stdout:
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
    return False


def installed(name):
    try:
        version(name)
        return True
    except PackageNotFoundError:
        return False


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    gpu = args.device == "cuda" or (args.device == "auto" and has_nvidia())
    flavor = "cu126" if gpu else "cpu"
    print("Đang cài môi trường chạy Windows:", flavor, flush=True)
    pip("install", "--upgrade", "pip", "setuptools", "wheel", "--index-url", PYPI)
    pip("install", "--only-binary=:all:", "torch==2.11.0+" + flavor,
        "torchvision==0.26.0+" + flavor,
        "--index-url", "https://download.pytorch.org/whl/" + flavor,
        "--extra-index-url", PYPI)
    # Gói ONNX CPU và GPU cùng dùng tên gói onnxruntime. Không để cả hai cùng được cài.
    ort = "onnxruntime-gpu" if gpu else "onnxruntime"
    other = "onnxruntime" if gpu else "onnxruntime-gpu"
    if installed(other):
        pip("uninstall", "-y", "onnxruntime", "onnxruntime-gpu")
    pip("install", "--only-binary=:all:", ort + "==1.23.2",
        "-r", str(ROOT / "requirements-windows-target.txt"), "--index-url", PYPI)
    pip("check")


if __name__ == "__main__":
    main()
