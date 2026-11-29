"""Common platform configuration and fail-fast validation."""
import json
from pathlib import Path


def validate_backend_contract(data):
    """Validate the selected inference backend without probing hardware.

    Keep legacy ONNX fields separate from the Ultralytics P10 schema. This
    catches missing keys before opening cameras, audio streams and workers.
    """
    detector=data.get('detector')
    if not isinstance(detector,dict):
        raise ValueError('Config detector must be an object')
    kind=detector.get('backend','yolov8_onnx')
    if kind not in ('ultralytics','yolov8_onnx'):
        raise ValueError('Unsupported detector.backend: '+str(kind))
    required=('model','confidence') if kind=='ultralytics' else ('model','confidence','iou')
    missing=[k for k in required if detector.get(k) is None]
    if missing:
        raise ValueError('Detector backend '+kind+' missing required setting(s): '+', '.join(missing))
    if kind=='ultralytics' and int(detector.get('imgsz',640))<=0:
        raise ValueError('Detector imgsz must be positive')
    if not 0<float(detector['confidence'])<=1:
        raise ValueError('Detector confidence must be in (0,1]')
    if kind=='yolov8_onnx' and not 0<float(detector['iou'])<=1:
        raise ValueError('Detector iou must be in (0,1]')
    depth=data.get('depth',{})
    if depth.get('enabled'):
        backend=depth.get('backend','onnx_v2')
        if backend not in ('onnx_v2','yolo26_metric','da3_metric'):
            raise ValueError('Unsupported depth.backend: '+str(backend))
        if backend=='da3_metric' and not depth.get('focal_px'):
            raise ValueError('da3_metric requires calibrated focal_px')
        if backend=='yolo26_metric' and int(depth.get('imgsz',768))<=0:
            raise ValueError('Depth imgsz must be positive')
    return data


def read_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_backend_contract(data)
    root = Path(__file__).resolve().parent.parent
    for key in ("camera", "detector", "depth", "tracker", "audio", "hrtf"):
        if key not in data: raise ValueError(f"Config missing {key}")
    for group, prop in (("detector","model"),("hrtf","file"),("depth","model")):
        value=data[group].get(prop)
        if value:
            p=Path(value)
            data[group][prop]=str(p if p.is_absolute() else root/p)
    if data.get('surfaces',{}).get('enabled',False):
        for key in ('model','prompt_embeddings'):
            raw=data['surfaces'].get(key)
            if not raw:raise ValueError('P10 surfaces requires '+key)
            loc=Path(raw)
            data['surfaces'][key]=str(loc if loc.is_absolute() else root/loc)
    sound_dir=data["audio"].get("real_sounds_dir")
    if sound_dir:
        p=Path(sound_dir)
        data["audio"]["real_sounds_dir"]=str(p if p.is_absolute() else root/p)
    event_cfg=data.get("audio_events",{})
    if not isinstance(event_cfg,dict):
        raise ValueError("audio_events must be an object")
    for prop in ("model","labels"):
        raw=event_cfg.get(prop)
        if raw:
            loc=Path(raw)
            event_cfg[prop]=str(loc if loc.is_absolute() else root/loc)
    if event_cfg.get("enabled"):
        event_rate=int(event_cfg.get("sample_rate",0))
        if event_rate!=0 and not 16000<=event_rate<=96000:
            raise ValueError("audio_events.sample_rate must be 0 (device default) or between 16000 and 96000")
        for prop in ("model","labels"):
            if not event_cfg.get(prop) or not Path(event_cfg[prop]).is_file():
                raise FileNotFoundError("Audio event " + prop + " missing: " + str(event_cfg.get(prop)))
        if Path(event_cfg["model"]).name.casefold()=="yamnet.onnx":
            external=Path(event_cfg["model"]).with_name("yamnet.data")
            if not external.is_file():
                raise FileNotFoundError("Audio event external ONNX weights missing: " + str(external))
        if not event_cfg.get("rules"):
            raise ValueError("audio_events.enabled requires at least one rule")
    if data["camera"]["width"]<=0 or data["camera"]["height"]<=0:
        raise ValueError("Camera dimensions must be positive")
    if data["audio"]["sample_rate"]<8000 or data["audio"]["channels"]!=2:
        raise ValueError("Stereo audio and sane sample rate required")
    if not Path(data["detector"]["model"]).is_file():
        raise FileNotFoundError("Detector model not found")
    if not Path(data["hrtf"]["file"]).is_file():
        raise FileNotFoundError("SOFA HRTF file not found")
    if data["depth"].get("enabled"):
        dpath=Path(data["depth"]["model"])
        allow_dir=(data['depth'].get('backend')=='da3_metric')
        if not (dpath.is_file() or (allow_dir and dpath.is_dir())):
            raise FileNotFoundError("Depth enabled but checkpoint missing: " + str(dpath))
    if data.get('surfaces',{}).get('enabled',False):
        for key in ('model','prompt_embeddings'):
            if not Path(data['surfaces'][key]).is_file():
                raise FileNotFoundError('Surface '+key+' missing: '+data['surfaces'][key])
    return data
