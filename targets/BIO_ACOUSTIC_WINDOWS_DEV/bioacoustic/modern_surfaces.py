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
    corridor_candidate:bool=False


class SurfaceWallConfirmation:
    """Chỉ xác nhận giả thuyết tường qua các lần suy luận ảnh độc lập."""
    WALL_LABELS={'wall','corner of wall','wall pair'}
    WALL_STATUSES={'PAIRED_WALLS_CANDIDATE'}

    def __init__(self, required_observations=2):
        self.required_observations=int(required_observations)
        if self.required_observations<1:
            raise ValueError('Số lần xác nhận tường phải từ 1 trở lên.')
        self.last_sequence=None
        self.pending_key=None
        self.pending_count=0
        self.confirmed_key=None

    @classmethod
    def _key(cls, alert):
        if alert is None:
            return None
        if (getattr(alert,'label',None) not in cls.WALL_LABELS and
                getattr(alert,'status',None) not in cls.WALL_STATUSES):
            return None
        return (getattr(alert,'status',None),getattr(alert,'direction',None),
                getattr(alert,'label',None))

    def observe(self, sequence, alert):
        """Lọc theo số khung nguồn để không đếm lặp kết quả trên mọi khung hiển thị."""
        sequence=int(sequence)
        key=self._key(alert)
        if sequence==self.last_sequence:
            return alert if key is None or key==self.confirmed_key else None
        self.last_sequence=sequence
        if key is None:
            self.pending_key=None
            self.pending_count=0
            self.confirmed_key=None
            return alert
        if key==self.pending_key:
            self.pending_count+=1
        else:
            self.pending_key=key
            self.pending_count=1
        self.confirmed_key=(key if self.pending_count>=self.required_observations else None)
        return alert if self.confirmed_key is not None else None

@dataclass(frozen=True)
class CorridorObservation:
    """Giả thuyết về hai tường dựa trên ảnh; không phải số đo bề rộng thực tế."""
    status:str
    gap_top_ratio:object=None
    gap_bottom_ratio:object=None
    confidence:float=0.0
    source:str='YOLOE_PAIRED_WALLS_UNVERIFIED'


def detect_paired_wall_corridor(regions, min_conf=.48):
    """Tìm hai mặt nạ tường ổn định có khoảng cách trên ảnh tăng dần về phía dưới.

    Chỉ dùng phân đoạn từ máy quay. Hệ thống không đo được bề rộng hành lang thật, không lập bản đồ
    sàn, không nhìn thấy tường trong suốt hoặc tường bị bỏ sót, và không xác nhận lối đi có thể qua được.
    """
    walls=[]
    for region in regions or ():
        if (region.label not in ('wall','corner of wall') or
                not np.isfinite(region.confidence) or region.confidence < min_conf):
            continue
        mask=np.asarray(region.mask,dtype=bool)
        if mask.ndim != 2 or min(mask.shape) < 32:
            continue
        walls.append((mask,float(region.confidence)))
    if not walls:
        return CorridorObservation('UNKNOWN')
    shape=walls[0][0].shape
    if any(mask.shape != shape for mask,_ in walls):
        return CorridorObservation('UNKNOWN')
    h,w=shape
    union=np.zeros((h,w),dtype=bool)
    for mask,_ in walls:
        union |= mask
    gaps=[]
    for y_ratio in (.42,.52,.62,.72,.82):
        y=int(h*y_ratio)
        half=max(2,int(h*.012))
        band=union[max(0,y-half):min(h,y+half+1)]
        left=band[:,int(w*.04):int(w*.50)]
        right=band[:,int(w*.50):int(w*.96)]
        if (left.size == 0 or right.size == 0 or
                np.mean(left)<.035 or np.mean(right)<.035):
            continue
        left_x=np.flatnonzero(np.any(left,axis=0))
        right_x=np.flatnonzero(np.any(right,axis=0))
        if left_x.size == 0 or right_x.size == 0:
            continue
        left_inner=int(w*.04)+int(left_x[-1])
        right_inner=int(w*.50)+int(right_x[0])
        gap=(right_inner-left_inner)/w
        if .08 < gap < .94:
            gaps.append((y_ratio,gap))
    if len(gaps)<3:
        return CorridorObservation('UNKNOWN')
    top=[gap for y,gap in gaps if y<=.62]
    bottom=[gap for y,gap in gaps if y>=.62]
    if not top or not bottom:
        return CorridorObservation('UNKNOWN')
    gap_top=float(np.median(top));gap_bottom=float(np.median(bottom))
    # Hành lang theo phối cảnh thường mở rộng về phía máy quay. Yêu cầu xu hướng
    # xu hướng lặp lại trong ảnh để giảm ghép nhầm các vật thể riêng lẻ.
    if gap_bottom-gap_top < .025:
        return CorridorObservation('UNKNOWN')
    confidence=float(np.mean([score for _,score in walls]))
    return CorridorObservation('PAIRED_WALLS_CANDIDATE',gap_top,gap_bottom,confidence)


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
                                min_region_fraction=.06, max_est_m=3.0,
                                wall_min_conf=.52):
    """Nhận diện vật cản nhìn thấy từ các mặt nạ trong vùng di chuyển.

    Góc hẹp hoặc cột có thể được nhận diện dựa trên chiều cao trong trường nhìn.
    Độ sâu tương ứng chỉ cung cấp ước lượng chưa kiểm chứng để chẩn đoán.
    """
    valid=[]
    depth=None if depth_m is None else np.asarray(depth_m,dtype=np.float32)
    for r in regions:
        required_conf=(max(min_conf,wall_min_conf)
                       if r.label in ('wall','corner of wall') else min_conf)
        if (r.label not in SURFACE_NAMES | STATIC_OBSTACLE_NAMES or
                not np.isfinite(r.confidence) or r.confidence<required_conf):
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
    corridor=detect_paired_wall_corridor(
        regions,min_conf=max(.48,min_conf,wall_min_conf))
    paired=corridor.status=='PAIRED_WALLS_CANDIDATE'
    if valid:
        best=max(valid,key=lambda t:t[0])[1]
        # Giữ nguyên mọi vật cản phía trước và vật cản bên không phải tường. Cặp
        # tường giải thích dấu hiệu tường chỉ ở một bên; cần thông báo một lần dưới dạng
        # thành một giả thuyết hành lang thay vì hai nguy cơ riêng biệt.
        if best.direction=='FRONT' or best.label not in ('wall','corner of wall'):
            return SurfaceAlert(best.status,best.direction,best.label,
                                best.estimated_surface_m,best.source,paired)
    if paired:
        return SurfaceAlert(corridor.status,'BOTH','wall pair',None,
                            corridor.source,True)
    return max(valid,key=lambda t:t[0])[1] if valid else SurfaceAlert('UNKNOWN','UNKNOWN','unknown')


def surface_speech(alert):
    if alert.status!='POSSIBLE_OBSTRUCTION':return None
    places={'FRONT':'phía trước','LEFT':'bên trái','RIGHT':'bên phải'}
    return (f'Có thể có {OBSTACLE_NAMES_VI.get(alert.label,"vật cản")} '
            f'{places.get(alert.direction,"gần máy quay")}. '
            'Chưa xác nhận khoảng cách an toàn. Hãy dừng và kiểm tra bằng gậy.')
