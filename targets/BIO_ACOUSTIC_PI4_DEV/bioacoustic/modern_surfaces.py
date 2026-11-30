"""Tùy chọn phân đoạn từ vựng mở để nhận diện tường/cửa/cầu thang.

Một vùng được nhận diện là 'wall' chỉ là *giả thuyết của mô hình*, KHÔNG phải chứng nhận lối đi an toàn.
Có thể bỏ sót vật thể, bề mặt trong suốt và vùng ngoài trường nhìn.
"""
from dataclasses import dataclass
import numpy as np
from .modern_models import _existing_model,_numpy,_model_predict

PROMPTS=('wall','corner of wall','door','glass door','staircase','step','backpack',
         'person','chair','table','pole','bollard','bicycle','dog','vehicle',
         'electric fan','shoe rack','doorbell','electric kettle','vacuum cleaner',
         'washing machine')
STATIC_OBSTACLE_NAMES={'backpack','chair','table','bicycle','vehicle','fan','shoe rack'}
SUPPORT_NAMES={'dog','person','doorbell','electric kettle','vacuum cleaner','washing machine'} | STATIC_OBSTACLE_NAMES
THIN_OBSTACLE_NAMES={'corner of wall','pole','bollard'}
OBSTACLE_NAMES_VI={
    'wall':'tường','corner of wall':'góc tường','door':'cửa',
    'glass door':'cửa kính','staircase':'cầu thang','step':'bậc thềm',
    'pole':'cột','bollard':'trụ chắn','backpack':'ba lô','chair':'ghế',
    'table':'bàn','bicycle':'xe đạp','vehicle':'phương tiện',
    'fan':'quạt','shoe rack':'kệ giày',
}
SURFACE_NAMES={'wall','corner of wall','glass door','door','staircase','step','pole','bollard'}

@dataclass(frozen=True)
class SemanticRegion:
    label:str
    confidence:float
    mask:object

@dataclass(frozen=True)
class SurfaceAlert:
    status:str  # POSSIBLE_OBSTRUCTION, UNKNOWN là các trạng thái nội bộ.
    direction:str
    label:str
    estimated_surface_m:object=None
    source:str='OPEN_VOCAB_UNVERIFIED'


class YOLOESurfaceModel:
    """YOLOE-26 với câu lệnh văn bản được cấu hình khi cài đặt, không phải lúc khởi động trực tiếp."""
    def __init__(self,path,prompts=PROMPTS,device=0,imgsz=640,model=None,apply_prompts=False,
                 prompt_embeddings=None,single_frame_cuda=False):
        if model is None:
            from ultralytics import YOLOE
            model=YOLOE(str(_existing_model(path)))
        if prompt_embeddings is not None:
            model.load_prompt_embeddings(str(_existing_model(prompt_embeddings)))
        elif apply_prompts:
            model.set_classes(list(prompts))
        else:
            raise ValueError('YOLOE P10 cần vector câu nhắc được tạo sẵn khi ngoại tuyến.')
        self.model=model;self.device=device;self.imgsz=int(imgsz)
        self.prompts=tuple(prompts)
        self.provider='YOLOE_'+str(device)
        self._frame_predictor = None
        if single_frame_cuda:
            from .cuda_frame_predictor import CudaFramePredictor
            self._frame_predictor = CudaFramePredictor(
                model, device, self.imgsz, conf=.30, retina_masks=True)

    def detect_surfaces(self,frame_bgr):
        import cv2
        h,w=frame_bgr.shape[:2]
        result=_model_predict(self.model,frame_bgr,self.device,self.imgsz,
                              conf=.30,retina_masks=True,frame_predictor=self._frame_predictor)
        if result.boxes is None or result.masks is None:return []
        ids=_numpy(result.boxes.cls).astype(int).reshape(-1)
        scores=_numpy(result.boxes.conf).reshape(-1)
        masks=_numpy(result.masks.data)
        output=[]
        for class_id,score,mask in zip(ids,scores,masks):
            label=str(result.names[int(class_id)] if isinstance(result.names,dict)
                      else result.names[int(class_id)])
            if label=='electric fan':label='fan'
            if label not in SURFACE_NAMES and label not in SUPPORT_NAMES:continue
            binary=(mask>0.5).astype(np.uint8)
            if binary.shape!=(h,w):binary=cv2.resize(binary,(w,h),interpolation=cv2.INTER_NEAREST)
            output.append(SemanticRegion(label,float(score),binary.astype(bool)))
        return output


def evaluate_surface_hypotheses(regions, depth_m=None, min_conf=.42,
                                min_region_fraction=.06, max_est_m=3.0):
    """Nhận diện vật cản nhìn thấy từ các mặt nạ trong vùng di chuyển.

    Góc hẹp hoặc cột có thể được nhận diện dựa trên chiều cao trong trường nhìn.
    Độ sâu tương ứng chỉ cung cấp ước lượng chưa kiểm chứng để chẩn đoán.
    """
    valid=[]
    depth=None if depth_m is None else np.asarray(depth_m,dtype=np.float32)
    for r in regions:
        if (r.label not in SURFACE_NAMES | STATIC_OBSTACLE_NAMES or
                not np.isfinite(r.confidence) or r.confidence<min_conf):
            continue
        mask=np.asarray(r.mask,dtype=bool)
        if mask.ndim!=2 or min(mask.shape)<24:
            continue
        h,w=mask.shape
        ya,yb=int(h*.24),int(h*.85)
        xa,xb=int(w*.08),int(w*.92)
        field=mask[ya:yb,xa:xb]
        occupied=np.count_nonzero(field)
        occupancy=occupied/field.size
        if occupancy<min_region_fraction:
            if r.label not in THIN_OBSTACLE_NAMES or occupancy<.012:
                continue
            if np.max(np.count_nonzero(field,axis=0))<.35*field.shape[0]:
                continue

        left_edge=int(w*.37)
        right_edge=int(w*.63)
        front=field[:,left_edge-xa:right_edge-xa]
        front_count=np.count_nonzero(front)
        if front_count>=.55*occupied or (
                front_count>=.30*occupied and front_count>=.06*front.size):
            direction='FRONT'
            xa,xb=left_edge,right_edge
        elif np.count_nonzero(field[:,:left_edge-xa])>=np.count_nonzero(field[:,right_edge-xa:]):
            direction='LEFT'
            xb=left_edge
        else:
            direction='RIGHT'
            xa=right_edge

        estimate=None
        if depth is not None and depth.shape==mask.shape:
            values=depth[ya:yb,xa:xb][mask[ya:yb,xa:xb]]
            samples=values[np.isfinite(values)&(values>0)]
            if samples.size>30 and samples.size>=.80*values.size:
                estimate=float(np.percentile(samples,25))
        priority=(direction=='FRONT',estimate is not None and estimate<=max_est_m,
                  occupancy*r.confidence)
        valid.append((priority,SurfaceAlert('POSSIBLE_OBSTRUCTION',direction,r.label,
                                          estimate,'YOLOE_SEGMENTATION_UNVERIFIED')))
    return max(valid,key=lambda t:t[0])[1] if valid else SurfaceAlert('UNKNOWN','UNKNOWN','unknown')


def surface_speech(alert):
    if alert.status!='POSSIBLE_OBSTRUCTION':return None
    places={'FRONT':'phía trước','LEFT':'bên trái','RIGHT':'bên phải'}
    return (f'Có thể có {OBSTACLE_NAMES_VI.get(alert.label,"vật cản")} '
            f'{places.get(alert.direction,"gần máy quay")}. '
            'Chưa xác nhận khoảng cách an toàn. Hãy dừng và kiểm tra bằng gậy.')
