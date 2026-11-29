"""P10 optional modern vision backends. No auto-download at runtime.

The wrappers are intentionally small and testable. Ultralytics and DA3 are
optional, installed explicitly for RTX mode. No accuracy/safety claims here.
"""
from pathlib import Path
import numpy as np
from .tracking import Detection
from .classification_quality import cautious_label


def _existing_model(path):
    p=Path(path)
    if not p.is_file() and not p.is_dir():
        raise FileNotFoundError(f"AI checkpoint not installed: {p}. Run the P10 model setup tool first.")
    # A ZIP download or a clone without Git LFS leaves a tiny text pointer in
    # place of the real checkpoint.  Catch it before Ultralytics/PyTorch emits
    # the misleading "invalid load key, 'v'" pickle error.
    if p.is_file() and p.stat().st_size < 1024:
        try:
            head=p.read_bytes()[:256]
        except OSError:
            head=b""
        if b"git-lfs.github.com/spec" in head or head.startswith(b"version https://git-lfs"):
            raise RuntimeError(
                f"Model {p} is a Git LFS pointer, not the checkpoint. "
                "Install Git LFS and run `git lfs pull` from the project root, "
                "then start BIO-ACOUSTIC again."
            )
    return p


def _numpy(t):
    if hasattr(t, 'detach'): t=t.detach()
    if hasattr(t, 'cpu'): t=t.cpu()
    if hasattr(t, 'numpy'): t=t.numpy()
    return np.asarray(t)


def metric_to_closeness(meters, near_m=0.5, far_m=15.0):
    """Stable inverse-metric cue; no per-image min-max normalization.

    This is a *model estimate*, not a validated collision range. Missing and
    nonphysical predictions stay NaN instead of being interpreted as FAR.
    """
    z=np.asarray(meters, dtype=np.float32)
    if not (0 < near_m < far_m):raise ValueError('Invalid metric cue range')
    valid = np.isfinite(z) & (z > 0)
    closeness = np.asarray((far_m - z) / (far_m - near_m))
    np.clip(closeness, 0, 1, out=closeness)
    np.copyto(closeness, np.nan, where=~valid)
    return closeness.astype(np.float32, copy=False)


def _model_predict(model, frame, device, imgsz, frame_predictor=None, **kwargs):
    if frame_predictor is not None:
        return frame_predictor(frame)
    return model.predict(source=frame,device=device,imgsz=imgsz,verbose=False,**kwargs)[0]


class UltralyticsDetector:
    """YOLO26 segment/detect inference -> the legacy Detection/Tracker API."""
    def __init__(self, path, confidence=.45, imgsz=640, device=0, model=None, *, copy_masks=True,
                 single_frame_cuda=False):
        if model is None:
            from ultralytics import YOLO
            model=YOLO(str(_existing_model(path)))
        self.model=model
        self.device=device
        self.imgsz=int(imgsz)
        self.confidence=float(confidence)
        self.provider='ULTRALYTICS_'+str(device)
        self.copy_masks = copy_masks
        self.last_masks=[]
        if self.imgsz<=0:raise ValueError('imgsz must be positive')
        self._frame_predictor = None
        if single_frame_cuda:
            from .cuda_frame_predictor import CudaFramePredictor
            self._frame_predictor = CudaFramePredictor(
                model, device, self.imgsz, priority=-1, conf=self.confidence, retina_masks=True)

    def detect(self, frame_bgr):
        h,w=frame_bgr.shape[:2]
        result=_model_predict(self.model,frame_bgr,self.device,self.imgsz,conf=self.confidence,
                              retina_masks=True, frame_predictor=self._frame_predictor)
        self.last_masks = []
        if result.boxes is None:return []
        if hasattr(result.boxes, "data"):
            primary = _numpy(result.boxes.data).reshape(-1, result.boxes.data.shape[-1])
            boxes, ids, conf = primary[:, :4], primary[:, -1].astype(int), primary[:, -2]
        else:
            boxes=_numpy(result.boxes.xyxy).reshape(-1,4)
            ids=_numpy(result.boxes.cls).astype(int).reshape(-1)
            conf=_numpy(result.boxes.conf).reshape(-1)
        names=result.names
        if self.copy_masks and getattr(result,'masks',None) is not None:
            raw=_numpy(result.masks.data)
            self.last_masks=[np.asarray(m>0.5,dtype=bool) for m in raw]
        if not len(boxes):
            return []
        # Clip all x/y coordinates together and preserve the predictor's results.
        clipped = boxes.copy()
        xs = clipped[:, ::2]
        ys = clipped[:, 1::2]
        np.clip(xs, 0, w, out=xs)
        np.clip(ys, 0, h, out=ys)
        output=[]
        for (x1,y1,x2,y2),cid,score in zip(clipped,ids,conf):
            if x2-x1<1 or y2-y1<1:continue
            name=str(names[int(cid)] if isinstance(names,dict) else names[int(cid)])
            # A single-class score cannot resolve strong dog/backpack confusion;
            # guard only known weak, ambiguous predictions.
            label,trusted=cautious_label(name,float(score),0.0)
            output.append(Detection((float(x1/w),float(y1/h),float(x2/w),float(y2/h)),
                                    int(cid) if trusted else -1,label,float(score)))
        return output


class YOLO26MetricDepth:
    """New Ultralytics YOLO26 depth API, returning *estimated* metres."""
    def __init__(self,path,imgsz=768,device=0,model=None,*,single_frame_cuda=False):
        if model is None:
            from ultralytics import YOLO
            model=YOLO(str(_existing_model(path)))
        self.model=model;self.imgsz=int(imgsz);self.device=device
        self.provider='ULTRALYTICS_'+str(device)
        self.metric_output_unverified=True
        self._frame_predictor = None
        if single_frame_cuda:
            from .cuda_frame_predictor import CudaFramePredictor
            self._frame_predictor = CudaFramePredictor(model, device, self.imgsz)

    def infer_metric(self, frame_bgr):
        import cv2
        result=_model_predict(self.model,frame_bgr,self.device,self.imgsz,
                              frame_predictor=self._frame_predictor)
        value=getattr(result,'depth',None)
        if value is None:raise RuntimeError('Model did not return .depth; wrong task/checkpoint?')
        z=_numpy(value.data).squeeze()
        if z.ndim!=2:raise ValueError('Metric depth must be 2D')
        h,w=frame_bgr.shape[:2]
        if z.shape!=(h,w):z=cv2.resize(z.astype(np.float32),(w,h))
        z=np.asarray(z,dtype=np.float32)
        valid = np.isfinite(z) & (z > 0)
        if 2 * np.count_nonzero(valid) < z.size:
            raise RuntimeError('More than 50% of metric depth samples invalid')
        np.copyto(z, np.nan, where=~valid)
        return z


class DA3MetricDepth:
    """Optional depth-anything-3 DA3METRIC-LARGE native API.

    Official metric conversion for the metric checkpoint uses camera focal
    pixels scaled to the output width and /300 (canonical focal). Keep FX from
    a calibrated camera, not from a guessed FOV, when doing quantitative QA.
    """
    def __init__(self, path, focal_px, process_res=504, device='cuda', model=None):
        if model is None:
            from depth_anything_3.api import DepthAnything3
            model=DepthAnything3.from_pretrained(str(_existing_model(path))).to(device)
        self.model=model;self.fx=float(focal_px);self.process_res=int(process_res)
        self.provider='DA3_'+str(device);self.metric_output_unverified=True
        if not np.isfinite(self.fx) or self.fx<=0:raise ValueError('Need calibrated focal_px')

    def infer_metric(self, frame_bgr):
        import cv2
        h,w=frame_bgr.shape[:2]
        rgb=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2RGB)
        prediction=self.model.inference([rgb],process_res=self.process_res)
        raw=np.asarray(prediction.depth[0],dtype=np.float32)
        if raw.ndim!=2:raise ValueError('Unexpected Depth Anything 3 depth shape')
        # Camera focal scales with DA3 processed image width.
        z=raw*(self.fx*raw.shape[1]/w)/300.0
        if z.shape!=(h,w):z=cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR)
        z=np.asarray(z,dtype=np.float32)
        z[~np.isfinite(z)|(z<=0)]=np.nan
        if np.mean(np.isfinite(z))<.5:raise RuntimeError('DA3 metric map invalid')
        return z


def build_detector(dc, require_cuda=False):
    from .detector import YoloDetector
    if dc.get('backend','yolov8_onnx')=='ultralytics':
        device=0 if require_cuda else dc.get('device','cpu')
        if require_cuda:
            import torch
            if not torch.cuda.is_available():raise RuntimeError('P10 requires real CUDA GPU')
        return UltralyticsDetector(dc['model'],dc.get('confidence',.45),dc.get('imgsz',640),
                                   device, copy_masks=dc.get('copy_masks', True),
                                   single_frame_cuda=dc.get('single_frame_cuda', False))
    return None


def build_metric_depth(dp,require_cuda=False):
    backend=dp.get('backend','onnx_v2')
    if backend not in ('yolo26_metric','da3_metric'):return None
    device=0 if require_cuda else dp.get('device','cpu')
    if require_cuda:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('P10 metric model requires actual CUDA GPU')
    if backend=='yolo26_metric':
        return YOLO26MetricDepth(dp['model'],dp.get('imgsz',768),device,
                                 single_frame_cuda=dp.get('single_frame_cuda', False))
    return DA3MetricDepth(dp['model'],dp['focal_px'],dp.get('process_res',504),
                          'cuda' if require_cuda else 'cpu')
