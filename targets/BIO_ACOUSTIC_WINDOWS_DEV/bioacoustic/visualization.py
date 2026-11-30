"""Chú thích khung hình xác định, có thể kiểm tra ngoại tuyến (công cụ hỗ trợ phát triển giao diện)."""
from .measurements import preview_measurement_lines


def draw_detection_measurements(image_bgr, scene_objects):
    import cv2
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError('Ảnh BGR có kích thước HxWx3 theo yêu cầu')
    height,width=image_bgr.shape[:2]
    if not height or not width:
        raise ValueError('Ảnh có kích thước rỗng.')
    for obj in scene_objects:
        x1,y1,x2,y2=obj.bbox_xyxy_norm
        a,b,c,d=(int(x1*width),int(y1*height),int(x2*width),int(y2*height))
        cv2.rectangle(image_bgr,(a,b),(c,d),(0,220,255),2)
        line1,line2=preview_measurement_lines(obj)
        cv2.putText(image_bgr,line1,(a,max(66,b-19)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.46,(0,220,255),1)
        cv2.putText(image_bgr,line2,(a,max(84,b-2)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.43,(0,220,255),1)
    return image_bgr


def make_depth_thumbnail(depth_map, width, height):
    import cv2
    import numpy as np

    a = np.asarray(depth_map)
    if a.ndim != 2 or not np.isfinite(a).any():
        return None
    compact = np.nan_to_num(a, nan=0., posinf=0., neginf=0.)
    thumb = cv2.resize(
        (np.clip(compact, 0, 1) * 255).astype(np.uint8),
        (max(80, min(192, width // 5)), max(60, min(108, height // 5))),
    )
    return cv2.applyColorMap(thumb, cv2.COLORMAP_TURBO)


def draw_path_diagnostic(frame_bgr, observation, depth_map=None, *, thumbnail=None):
    """Lớp phủ chẩn đoán có giám sát; không xác nhận bằng hình ảnh rằng đường đi thông thoáng."""
    import cv2
    h, w=frame_bgr.shape[:2]
    title={'POSSIBLE_OBSTRUCTION':'NGHI CÓ VẬT CẢN - KIỂM TRA BẰNG GẬY',
           'UNKNOWN':'CHƯA BIẾT KHOẢNG TRỐNG PHÍA TRƯỚC - KHÔNG DỰA VÀO THÔNG TIN NÀY',
           'NO_INDICATION':'CHƯA CÓ DẤU HIỆU - LỐI ĐI CHƯA ĐƯỢC XÁC NHẬN'}.get(
               observation.status,'LỐI ĐI CHƯA ĐƯỢC XÁC NHẬN')
    color=(0,0,255) if observation.status=='POSSIBLE_OBSTRUCTION' else (0,180,255)
    cv2.putText(frame_bgr,title,(8,min(h-10,110)),cv2.FONT_HERSHEY_SIMPLEX,.46,color,2)
    if thumbnail is None and depth_map is not None:
        thumbnail = make_depth_thumbnail(depth_map, w, h)
    if thumbnail is not None:
        th, tw = thumbnail.shape[:2]
        if h > th + 10 and w > tw + 10:
            frame_bgr[h-th-8:h-8, w-tw-8:w-8] = thumbnail
            cv2.putText(frame_bgr,'CHỈ MANG TÍNH TƯƠNG ĐỐI',(w-tw-8,h-th-13),
                        cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1)
    return frame_bgr
