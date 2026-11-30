"""Cấu hình nền tảng dùng chung và xác thực dừng ngay khi có lỗi."""
import json
from pathlib import Path


def validate_backend_contract(data):
    """Xác thực bộ thực thi suy luận đã chọn mà không dò phần cứng.

    Giữ riêng các trường ONNX cũ với cấu trúc cấu hình Ultralytics P10. Cách này
    phát hiện khóa bị thiếu trước khi mở máy quay, luồng âm thanh và các luồng nền.
    """
    detector=data.get('detector')
    if not isinstance(detector,dict):
        raise ValueError('Mục cấu hình bộ nhận diện (detector) phải là một đối tượng.')
    kind=detector.get('backend','yolov8_onnx')
    if kind not in ('ultralytics','yolov8_onnx'):
        raise ValueError('detector.backend không được hỗ trợ: '+str(kind))
    required=('model','confidence') if kind=='ultralytics' else ('model','confidence','iou')
    missing=[k for k in required if detector.get(k) is None]
    if missing:
        raise ValueError('Bộ nhận diện '+kind+' thiếu thiết lập bắt buộc: '+', '.join(missing))
    if kind=='ultralytics' and int(detector.get('imgsz',640))<=0:
        raise ValueError('imgsz của bộ nhận diện phải là số dương.')
    if not 0<float(detector['confidence'])<=1:
        raise ValueError('confidence của bộ nhận diện phải nằm trong khoảng (0, 1].')
    if kind=='yolov8_onnx' and not 0<float(detector['iou'])<=1:
        raise ValueError('iou của bộ nhận diện phải nằm trong khoảng (0, 1].')
    depth=data.get('depth',{})
    if depth.get('enabled'):
        backend=depth.get('backend','onnx_v2')
        if backend not in ('onnx_v2','yolo26_metric','da3_metric'):
            raise ValueError('depth.backend không được hỗ trợ: '+str(backend))
        if backend=='da3_metric' and not depth.get('focal_px'):
            raise ValueError('da3_metric cần focal_px đã hiệu chuẩn.')
        if backend=='yolo26_metric' and int(depth.get('imgsz',768))<=0:
            raise ValueError('imgsz của mô hình độ sâu phải là số dương.')
    return data


def read_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_backend_contract(data)
    root = Path(__file__).resolve().parent.parent
    for key in ("camera", "detector", "depth", "tracker", "audio", "hrtf"):
        if key not in data: raise ValueError(f"Thiếu mục cấu hình {key}")
    for group, prop in (("detector","model"),("hrtf","file"),("depth","model")):
        value=data[group].get(prop)
        if value:
            p=Path(value)
            data[group][prop]=str(p if p.is_absolute() else root/p)
    if data.get('surfaces',{}).get('enabled',False):
        for key in ('model','prompt_embeddings'):
            raw=data['surfaces'].get(key)
            if not raw:raise ValueError('P10 surfaces cần '+key)
            loc=Path(raw)
            data['surfaces'][key]=str(loc if loc.is_absolute() else root/loc)
    sound_dir=data["audio"].get("real_sounds_dir")
    if sound_dir:
        p=Path(sound_dir)
        data["audio"]["real_sounds_dir"]=str(p if p.is_absolute() else root/p)
    event_cfg=data.get("audio_events",{})
    if not isinstance(event_cfg,dict):
        raise ValueError("audio_events phải là một đối tượng.")
    for prop in ("model","labels"):
        raw=event_cfg.get(prop)
        if raw:
            loc=Path(raw)
            event_cfg[prop]=str(loc if loc.is_absolute() else root/loc)
    if event_cfg.get("enabled"):
        event_rate=int(event_cfg.get("sample_rate",0))
        if event_rate!=0 and not 16000<=event_rate<=96000:
            raise ValueError("audio_events.sample_rate phải là 0 (mặc định của thiết bị) hoặc từ 16000 đến 96000.")
        for prop in ("model","labels"):
            if not event_cfg.get(prop) or not Path(event_cfg[prop]).is_file():
                raise FileNotFoundError("Sự kiện âm thanh " + prop + " bị thiếu: " + str(event_cfg.get(prop)))
        if Path(event_cfg["model"]).name.casefold()=="yamnet.onnx":
            external=Path(event_cfg["model"]).with_name("yamnet.data")
            if not external.is_file():
                raise FileNotFoundError("Thiếu trọng số ONNX bên ngoài của mô hình sự kiện âm thanh: " + str(external))
        if not event_cfg.get("rules"):
            raise ValueError("audio_events.enabled yêu cầu có ít nhất một quy tắc.")
    if data["camera"]["width"]<=0 or data["camera"]["height"]<=0:
        raise ValueError("Kích thước máy quay phải là số dương.")
    if data["audio"]["sample_rate"]<8000 or data["audio"]["channels"]!=2:
        raise ValueError("Cần âm thanh hai kênh và tần số lấy mẫu hợp lệ.")
    if not Path(data["detector"]["model"]).is_file():
        raise FileNotFoundError("Không tìm thấy mô hình bộ nhận diện.")
    if not Path(data["hrtf"]["file"]).is_file():
        raise FileNotFoundError("Không tìm thấy tệp HRTF SOFA.")
    if data["depth"].get("enabled"):
        dpath=Path(data["depth"]["model"])
        allow_dir=(data['depth'].get('backend')=='da3_metric')
        if not (dpath.is_file() or (allow_dir and dpath.is_dir())):
            raise FileNotFoundError("Đã bật mô hình độ sâu nhưng thiếu tệp trọng số: " + str(dpath))
    if data.get('surfaces',{}).get('enabled',False):
        for key in ('model','prompt_embeddings'):
            if not Path(data['surfaces'][key]).is_file():
                raise FileNotFoundError('Thiếu tệp mô hình bề mặt '+key+': '+data['surfaces'][key])
    return data
