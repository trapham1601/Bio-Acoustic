"""Thực thi CUDA trên một khung hình bằng các bước dự đoán Ultralytics đã xác thực."""
import threading


class CudaFramePredictor:
    """Cho từng mô hình chạy trên luồng riêng, không đồng bộ thời gian toàn thiết bị."""

    SUPPORTED_VERSION = "8.4.215"

    def __init__(self, model, device, imgsz, *, priority=0, **options):
        import torch
        import ultralytics

        self.model = model
        self.device = device
        self.imgsz = imgsz
        self.options = options
        self.lock = threading.Lock()
        self.predictor = None
        self.stream = None
        if (ultralytics.__version__ == self.SUPPORTED_VERSION
                and torch.cuda.is_available() and str(device) != "cpu"):
            self.stream = torch.cuda.Stream(device=device, priority=priority)
            self.stream.wait_stream(torch.cuda.current_stream(device=device))
        else:
            print("CUDA_FRAME_PREDICTOR: dùng phương thức dự đoán công khai", ultralytics.__version__, flush=True)

    def _public_predict(self, frame):
        return self.model.predict(source=frame, device=self.device, imgsz=self.imgsz,
                                  verbose=False, **self.options)[0]

    def __call__(self, frame):
        if self.stream is None:
            return self._public_predict(frame)
        import torch

        with self.lock, torch.inference_mode(), torch.cuda.stream(self.stream):
            if self.predictor is None:
                # Để API công khai cấu hình tác vụ, câu lệnh lớp, độ chính xác,
                # xử lý hình dạng và làm nóng mô hình trước khi dùng lại các giai đoạn nội bộ.
                result = self._public_predict(frame)
                predictor = self.model.predictor
                methods = ("preprocess", "inference", "postprocess", "finalize_results")
                if (hasattr(predictor, "_lock") and
                        all(callable(getattr(predictor, name, None)) for name in methods)):
                    self.predictor = predictor
                else:
                    self.stream.synchronize()
                    self.stream = None
                    print("Phương án dự phòng API công khai CUDA_FRAME_PREDICTOR: thiếu bước dự đoán", flush=True)
                    return result
            else:
                predictor = self.predictor
                with predictor._lock:
                    predictor.batch = (["image0.jpg"], [frame], [""])
                    tensor = predictor.preprocess([frame])
                    predictions = predictor.inference(tensor)
                    results = predictor.postprocess(predictions, tensor, [frame])
                    result = predictor.finalize_results(results)[0]
            # Bộ kết nối hiện có sẽ chuyển kết quả sang CPU sau lệnh gọi này.
            # Đồng bộ luồng của mô hình trước khi chuyển tensor cho bên gọi.
            self.stream.synchronize()
            return result
