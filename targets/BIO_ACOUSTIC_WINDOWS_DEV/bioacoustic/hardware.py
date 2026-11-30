"""Chọn thiết bị chạy rõ ràng mà không nới lỏng hồ sơ đo chuẩn nghiêm ngặt."""
from copy import deepcopy
from contextlib import contextmanager
from collections import deque
import os
import threading

GIB = 1024**3
CPU_PROFILES = {
    "ultralite": (256, 320, 256, 3., 1., .5, 1),
    "lite": (320, 384, 320, 5., 1.5, .7, 2),
    "balanced": (416, 512, 416, 8., 2., 1., 3),
    "performance": (512, 640, 512, 12., 3., 1.2, 4),
}


def memory_status():
    if os.name != "nt":
        return {}
    import ctypes
    from ctypes import wintypes
    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_uint64) for name in
            ("total_phys", "avail_phys", "total_pagefile", "avail_pagefile",
             "total_virtual", "avail_virtual", "avail_extended_virtual")]
    status = Status()
    status.length = ctypes.sizeof(status)
    fn = ctypes.windll.kernel32.GlobalMemoryStatusEx
    fn.argtypes = [ctypes.POINTER(Status)]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(status)):
        return {}
    return {"total_ram": status.total_phys, "available_ram": status.avail_phys,
            "available_commit": status.avail_pagefile, "commit_limit": status.total_pagefile}


def choose_cpu_profile(memory):
    total = memory.get("total_ram", 8*GIB)
    free = memory.get("available_ram", 4*GIB)
    commit = memory.get("available_commit", 8*GIB)
    if total < 6*GIB or free < 1.5*GIB or commit < 3*GIB:
        return "ultralite"
    if total < 12*GIB or free < 4*GIB or commit < 6*GIB:
        return "lite"
    if total < 24*GIB or free < 10*GIB or commit < 12*GIB:
        return "balanced"
    return "performance"


def prepare_cpu(cfg):
    inference = cfg["inference"]
    memory = memory_status()
    print("CPU_PROFILE", inference["cpu_profile"], "MEMORY_BYTES", memory, flush=True)
    commit = memory.get("available_commit")
    if commit is not None and commit < 768*1024**2:
        raise RuntimeError("CPU_MEMORY_LOW: Bộ nhớ cam kết còn trống dưới 768 MiB. Hãy đóng ứng dụng khác, bật bộ nhớ ảo do hệ thống quản lý rồi khởi động lại.")
    if commit is not None and commit < 3*GIB:
        print("CPU_MEMORY_WARNING: có thể không đủ bộ nhớ cho ba mô hình.", flush=True)
    threads = inference["cpu_threads"]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        print("CPU_THREAD_WARNING: nhóm luồng liên kết đã được khởi tạo.", flush=True)
    import cv2
    cv2.setNumThreads(1)


class InferenceGate:
    """Tiếp nhận theo FIFO, có xét tín hiệu dừng; vùng nhớ làm việc của các mô hình CPU không chồng lấn."""
    def __init__(self):
        self.condition = threading.Condition()
        self.queue = deque()
        self.busy = False

    @contextmanager
    def hold(self, stop):
        token = object()
        with self.condition:
            self.queue.append(token)
            while self.busy or self.queue[0] is not token:
                if stop.is_set():
                    break
                self.condition.wait(.05)
            admitted = not stop.is_set()
            self.queue.remove(token)
            if admitted:
                self.busy = True
            self.condition.notify_all()
        try:
            yield admitted
        finally:
            if admitted:
                with self.condition:
                    self.busy = False
                    self.condition.notify_all()



def cuda_probe():
    import torch
    try:
        if not torch.cuda.is_available():
            return False, "CUDA không khả dụng"
        # Trình điều khiển vẫn có thể liệt kê thiết bị dù bản torch này không chạy được trên thiết bị đó.
        torch.ones(1, device="cuda:0").add_(1).cpu()
        torch.cuda.synchronize(0)
        return True, torch.cuda.get_device_name(0)
    except (RuntimeError, AssertionError, OSError) as exc:
        return False, str(exc)


def configure_device(config, requested="auto", probe=None, *, cpu_profile="auto", memory=None):
    if cpu_profile not in ("auto", *CPU_PROFILES):
        raise ValueError("Hồ sơ CPU không xác định: "+str(cpu_profile))
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Chế độ thiết bị không xác định: " + str(requested))
    cfg = deepcopy(config)
    usable, reason = (False, "CPU explicitly requested")
    if requested != "cpu":
        usable, reason = (probe or cuda_probe)()
    if requested == "cuda" and not usable:
        raise RuntimeError("CUDA requested but unusable: " + reason +
                           " . Hãy dùng --device cpu hoặc --device auto.")
    gpu = usable and requested != "cpu"
    inference = cfg.setdefault("inference", {})
    inference["require_cuda"] = gpu
    inference["provider_preference"] = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                                        if gpu else ["CPUExecutionProvider"])
    inference["runtime_device"] = "cuda" if gpu else "cpu"
    camera = cfg.get("camera", {})
    if cfg.get("platform") == "windows" and camera.get("auto_recover"):
        camera["adaptive_modes"] = True
        if not gpu:
            camera.update(backend="dshow", fourcc="YUY2", width=640, height=480,
                          target_fps=30, minimum_usable_fps=10)
    if not gpu:
        memory = memory_status() if memory is None else memory
        name = choose_cpu_profile(memory) if cpu_profile == "auto" else cpu_profile
        det, depth, surf, dhz, phz, shz, threads = CPU_PROFILES[name]
        inference.update(cpu_profile=name, cpu_threads=min(threads, os.cpu_count() or 1),
                         serial_inference=True, memory=memory)
        for group_name, cap, rate in (("detector", det, dhz), ("depth", depth, phz),
                                      ("surfaces", surf, shz)):
            group = cfg.get(group_name)
            if not group:
                continue
            group["device"] = "cpu"
            group["single_frame_cuda"] = False
            group["cpu_threads"] = inference["cpu_threads"]
            if "imgsz" in group:
                group["imgsz"] = min(int(group["imgsz"]), cap)
            group["update_hz"] = min(float(group.get("update_hz", rate)), rate)
        cfg["profile"] = str(cfg.get("profile", "WINDOWS")) + "_CPU_" + name.upper()
    return cfg, reason
