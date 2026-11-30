"""Đối chiếu giữa các mô hình để xử lý nhầm lẫn chó/ba lô, theo hướng thận trọng.

Không để một bộ phân loại thay thế kết quả khác bằng nhãn mới có thể sai.
Nếu mô hình độc lập thứ hai bất đồng rõ rệt tại cùng vị trí trên ảnh,
hãy dùng nhãn 'unidentified object' thay vì phát tiếng chó sủa cho ba lô.
"""
from .tracking import Detection
import numpy as np

CONTRADICTIONS=frozenset((('dog','backpack'),('backpack','dog')))


def _fraction_of_mask_in_box(mask, bbox):
    mask=np.asarray(mask,dtype=bool)
    if mask.ndim!=2:return 0
    h,w=mask.shape
    x1,y1,x2,y2=bbox
    xa=max(0,int(x1*w));xb=min(w,max(xa+1,int(np.ceil(x2*w))))
    ya=max(0,int(y1*h));yb=min(h,max(ya+1,int(np.ceil(y2*h))))
    selection=mask[ya:yb,xa:xb]
    return float(np.mean(selection)) if selection.size else 0


def review_conflicting_labels(detections,regions,confidence_threshold=.78,
                              overlap_fraction=.28):
    out=[]
    for d in detections:
        uncertain=False
        for region in regions:
            if (d.class_name,region.label) not in CONTRADICTIONS:continue
            if region.confidence<confidence_threshold:continue
            if _fraction_of_mask_in_box(region.mask,d.box)>=overlap_fraction:
                uncertain=True;break
        out.append(Detection(d.box,-1,'unidentified object',d.confidence) if uncertain else d)
    return out
