"""Bộ nhận diện YOLOv8n ONNX phát triển từ TEST 1.3 của người dùng, có lựa chọn trình thực thi.

Hỗ trợ đầu ra YOLOv8 thông thường [1, 84, 8400] / [1, 8400, 84].
"""
from math import isfinite
from pathlib import Path
import json
import numpy as np
from .geometry import bbox_iou
from .tracking import Detection
from .classification_quality import cautious_label
from .onnx_cpu import CancellableOnnxModel, cpu_session_options

COCO_LABELS = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(",")


_NORMALIZED_BYTE = np.arange(256, dtype=np.float32) / 255


def class_aware_nms(boxes, scores, labels, threshold):
    indices = sorted(range(len(boxes)), key=lambda x: scores[x], reverse=True)
    kept = []
    for i in indices:
        if all(labels[i] != labels[j] or bbox_iou(boxes[i],boxes[j]) <= threshold for j in kept):
            kept.append(i)
    return kept


class YoloDetector(CancellableOnnxModel):
    def __init__(self, model_path, providers=None, confidence=0.45, iou=0.45, input_width=0, input_height=0, require_cuda=False, *, cpu_threads=None):
        import onnxruntime as ort
        self.path = Path(model_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Thiếu tệp mô hình bộ nhận diện ONNX: {self.path}")
        self.labels = self._load_labels(self.path)
        if require_cuda and hasattr(ort,"preload_dlls"):
            try: ort.preload_dlls()
            except Exception as exc:
                raise RuntimeError("Không nạp được trước các DLL CUDA/cuDNN: "+str(exc)) from exc
        available = ort.get_available_providers()
        if require_cuda and "CUDAExecutionProvider" not in available:
            raise RuntimeError("Cần GPU RTX nhưng CUDAExecutionProvider không khả dụng. Chạy INSTALL_GPU_AND_SOUNDS.cmd; hiện có="+str(available))
        desired = providers or ["CPUExecutionProvider"]
        selected = [p for p in desired if p in available]
        if not selected:
            raise RuntimeError(f"Không có bộ thực thi ONNX được yêu cầu. yêu cầu={desired}; thực tế={available}")
        if cpu_threads is not None and (require_cuda or selected[0] != "CPUExecutionProvider"):
            raise ValueError("cpu_threads chỉ dùng được với CPUExecutionProvider")
        if require_cuda:
            # Không âm thầm chuyển sang CPU; xác minh bộ thực thi thực tế sau khi tạo phiên.
            selected=["CUDAExecutionProvider"]
            so=ort.SessionOptions()
            so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session=ort.InferenceSession(str(self.path),sess_options=so,providers=selected)
        elif cpu_threads is not None:
            options = cpu_session_options(ort, cpu_threads)
            self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=selected)
        else:
            self.session = ort.InferenceSession(str(self.path),providers=selected)
        self.provider = self.session.get_providers()[0]
        if require_cuda and self.provider!="CUDAExecutionProvider":
            raise RuntimeError("YOLO không khởi động được trên RTX CUDA. Bộ thực thi thực tế="+self.provider)
        inp = self.session.get_inputs()[0]
        self.name = inp.name
        shape = inp.shape
        self.in_h = int(input_height or (shape[2] if isinstance(shape[2],int) else 640))
        self.in_w = int(input_width or (shape[3] if isinstance(shape[3],int) else 640))
        self.confidence=float(confidence)
        self.iou=float(iou)

    @staticmethod
    def _load_labels(model_path):
        """Nạp tên lớp đã xuất cùng thư mục với mô hình ONNX tùy chỉnh.

        Huấn luyện tùy chỉnh tạo ``<model-stem>.labels.json`` dưới dạng mảng
        chuỗi có thứ tự. Mô hình Pi đi kèm giữ nguyên thứ tự lớp COCO ban đầu.
        """
        sidecar = Path(model_path).with_suffix(".labels.json")
        if not sidecar.is_file():
            return tuple(COCO_LABELS)
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Không đọc được tệp nhãn phụ của bộ nhận diện {sidecar}: {exc}") from exc
        if isinstance(payload, dict):
            payload = payload.get("names", payload)
        if isinstance(payload, dict):
            try:
                keys = sorted(payload, key=lambda value: int(value))
                if [int(key) for key in keys] != list(range(len(keys))):
                    raise ValueError("Mã nhãn bộ nhận diện phải liên tục và bắt đầu từ 0.")
                labels = [payload[key] for key in keys]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Mã nhãn bộ nhận diện trong {sidecar} không hợp lệ: {exc}") from exc
        elif isinstance(payload, list):
            labels = payload
        else:
            raise ValueError(f"Nhãn của bộ nhận diện trong {sidecar} phải là mảng hoặc bản đồ tên")
        if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError(f"Nhãn của bộ nhận diện trong {sidecar} phải là chuỗi không được để trống")
        labels = tuple(label.strip() for label in labels)
        if len(set(labels)) != len(labels):
            raise ValueError(f"Nhãn của bộ nhận diện trong {sidecar} bị trùng lặp")
        return labels

    def detect(self, image_bgr):
        import cv2
        height,width = image_bgr.shape[:2]
        scale = min(self.in_w/width,self.in_h/height)
        nw,nh = int(round(width*scale)),int(round(height*scale))
        px,py = (self.in_w-nw)//2,(self.in_h-nh)//2
        resized = cv2.resize(image_bgr, (nw, nh)).astype(np.uint8, copy=False)
        if resized.ndim != 3 or resized.shape[2] != 3:
            raise ValueError("Cần ảnh BGR có ba kênh.")
        # Ghi trực tiếp các mặt phẳng RGB đã chuẩn hóa vào vùng letterbox, không tạo bản sao HWC số thực.
        blob = np.full((1, 3, self.in_h, self.in_w), _NORMALIZED_BYTE[114], dtype=np.float32)
        for channel in range(3):
            plane = blob[0, channel, py:py + nh, px:px + nw]
            cv2.LUT(cv2.extractChannel(resized, 2 - channel), _NORMALIZED_BYTE, dst=plane)
        pred = np.asarray(self._run_onnx({self.name:blob})[0])
        if pred.ndim == 3: pred = pred[0]
        if pred.ndim != 2:
            raise ValueError(f"Đầu ra YOLO không được hỗ trợ {pred.shape}")
        columns = 4 + len(self.labels)
        if pred.shape[0] == columns and pred.shape[1] != columns:
            pred = pred.T
        if pred.shape[1] != columns:
            raise ValueError(
                f"Cần đầu ra YOLO thô có {len(self.labels)} lớp "
                f"([N,{columns}] hoặc [{columns},N]); nhận được {pred.shape}, tệp mô hình xuất không tương thích"
            )
        accepted = np.max(pred[:, 4:], axis=1) >= self.confidence
        rows = pred[accepted]
        if not len(rows):
            return []
        scores_by_cls = rows[:, 4:]
        ids = np.argmax(scores_by_cls, axis=1)
        scores = scores_by_cls[np.arange(len(rows)), ids]
        # Chỉ đánh giá độ mơ hồ ở các hàng có thể vượt qua ngưỡng tin cậy.
        runner_up = np.partition(scores_by_cls, -2, axis=1)[:, -2]
        boxes=[]; values=[]; class_ids=[]
        for row, cid, score, second in zip(rows, ids, scores, runner_up):
            cx,cy,bw,bh = map(float,row[:4])
            if not all(map(isfinite, (cx, cy, bw, bh))) or not 0 <= second <= score <= 1:
                continue
            # Đầu ra YOLOv8 chuẩn dùng tọa độ pixel. Không suy đoán mơ hồ theo từng hàng.
            a,b,c,d = ((cx-bw/2-px)/scale,(cy-bh/2-py)/scale,
                         (cx+bw/2-px)/scale,(cy+bh/2-py)/scale)
            a,c = np.clip([a,c],0,width); b,d = np.clip([b,d],0,height)
            if c-a<=0 or d-b<=0: continue
            boxes.append((a/width,b/height,c/width,d/height))
            values.append(float(score));class_ids.append((int(cid),float(second)))
        # NMS cần so sánh mã lớp gốc, không so sánh siêu dữ liệu độ bất định.
        keep=class_aware_nms(boxes,values,[v[0] for v in class_ids],self.iou)
        output=[]
        for i in keep:
            raw_id,second=class_ids[i]
            label, trusted=cautious_label(self.labels[raw_id],values[i],second)
            output.append(Detection(tuple(boxes[i]),raw_id if trusted else -1,label,values[i]))
        return output
