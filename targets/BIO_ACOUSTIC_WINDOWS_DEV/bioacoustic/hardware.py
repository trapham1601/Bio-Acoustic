"""Select an explicit runtime device without weakening the strict benchmark profile."""
from copy import deepcopy


def cuda_probe():
    import torch
    try:
        if not torch.cuda.is_available():
            return False, "CUDA unavailable"
        # A driver can enumerate a device even if this torch build cannot execute on it.
        torch.ones(1, device="cuda:0").add_(1).cpu()
        torch.cuda.synchronize(0)
        return True, torch.cuda.get_device_name(0)
    except (RuntimeError, AssertionError, OSError) as exc:
        return False, str(exc)


def configure_device(config, requested="auto", probe=None):
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Unknown device mode: " + str(requested))
    cfg = deepcopy(config)
    usable, reason = (False, "CPU explicitly requested")
    if requested != "cpu":
        usable, reason = (probe or cuda_probe)()
    if requested == "cuda" and not usable:
        raise RuntimeError("CUDA requested but unusable: " + reason +
                           ". Use --device cpu or --device auto.")
    gpu = usable and requested != "cpu"
    inference = cfg.setdefault("inference", {})
    inference["require_cuda"] = gpu
    inference["provider_preference"] = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                                        if gpu else ["CPUExecutionProvider"])
    inference["runtime_device"] = "cuda" if gpu else "cpu"
    if not gpu:
        # Same checkpoints; only reduce inference input/rate, not camera or safety freshness.
        for name, cap in (("detector", 416), ("depth", 512), ("surfaces", 416)):
            group = cfg.get(name)
            if not group:
                continue
            group["device"] = "cpu"
            group["single_frame_cuda"] = False
            if "imgsz" in group:
                group["imgsz"] = min(int(group["imgsz"]), cap)
        for name, cap in (("depth", 2.0), ("surfaces", 0.7)):
            group = cfg.get(name, {})
            if "update_hz" in group:
                group["update_hz"] = min(float(group["update_hz"]), cap)
        cfg["profile"] = str(cfg.get("profile", "WINDOWS")) + "_CPU_EXPERIMENTAL"
    return cfg, reason
