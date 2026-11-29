"""Single-frame CUDA execution using the validated Ultralytics predictor stages."""
import threading


class CudaFramePredictor:
    """Keep independent models on their own stream without device-wide timing barriers."""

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
            print("CUDA_FRAME_PREDICTOR public API fallback", ultralytics.__version__, flush=True)

    def _public_predict(self, frame):
        return self.model.predict(source=frame, device=self.device, imgsz=self.imgsz,
                                  verbose=False, **self.options)[0]

    def __call__(self, frame):
        if self.stream is None:
            return self._public_predict(frame)
        import torch

        with self.lock, torch.inference_mode(), torch.cuda.stream(self.stream):
            if self.predictor is None:
                # Let the public API configure task, class prompts, precision,
                # shape handling and warm-up before reusing its own stages.
                result = self._public_predict(frame)
                predictor = self.model.predictor
                methods = ("preprocess", "inference", "postprocess", "finalize_results")
                if (hasattr(predictor, "_lock") and
                        all(callable(getattr(predictor, name, None)) for name in methods)):
                    self.predictor = predictor
                else:
                    self.stream.synchronize()
                    self.stream = None
                    print("CUDA_FRAME_PREDICTOR public API fallback: missing predictor stage", flush=True)
                    return result
            else:
                predictor = self.predictor
                with predictor._lock:
                    predictor.batch = (["image0.jpg"], [frame], [""])
                    tensor = predictor.preprocess([frame])
                    predictions = predictor.inference(tensor)
                    results = predictor.postprocess(predictions, tensor, [frame])
                    result = predictor.finalize_results(results)[0]
            # Results are converted to CPU by existing adapters after this call.
            # Synchronize this model's stream before handing tensors to callers.
            self.stream.synchronize()
            return result
