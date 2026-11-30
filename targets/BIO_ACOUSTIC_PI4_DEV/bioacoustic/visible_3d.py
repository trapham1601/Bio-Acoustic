"""Đám mây điểm bề mặt nhìn thấy đang thử nghiệm, tạo từ độ sâu theo mét của một khung hình.

Chiếu ngược một ảnh đơn KHÔNG khôi phục được bề mặt phía sau, hình dạng đầy đủ,
hình học ngoài trường nhìn, thể tích vật lý hay khoảng trống có thể đi qua.
"""
from pathlib import Path
import numpy as np


def unproject_visible_surface(depth_m, fx_px, fy_px, cx_px=None, cy_px=None, stride=4):
    """Tọa độ xyz của máy quay theo hình học lỗ kim (x sang phải, y hướng xuống, z hướng trước)."""
    depth=np.asarray(depth_m,dtype=np.float32)
    if depth.ndim!=2 or min(depth.shape)<2:raise ValueError('Bản đồ độ sâu phải là mảng hai chiều.')
    if not np.isfinite([fx_px,fy_px]).all() or fx_px<=0 or fy_px<=0:
        raise ValueError('Cần tiêu cự đã hiệu chuẩn có giá trị dương.')
    if int(stride)<1:raise ValueError('stride phải là số dương.')
    h,w=depth.shape
    cx=(w-1)/2 if cx_px is None else float(cx_px)
    cy=(h-1)/2 if cy_px is None else float(cy_px)
    ys,xs=np.mgrid[0:h:int(stride),0:w:int(stride)]
    z=depth[::int(stride),::int(stride)]
    ok=np.isfinite(z)&(z>0)&(z<=150)
    xyz=np.column_stack(((xs[ok]-cx)*z[ok]/fx_px,
                         (ys[ok]-cy)*z[ok]/fy_px,z[ok]))
    return np.asarray(xyz,dtype=np.float32)


def save_point_cloud_ply(path,xyz):
    """Ghi PLY ASCII đơn giản chỉ gồm XYZ hữu hạn; không khẳng định lưới kín."""
    cloud=np.asarray(xyz,dtype=np.float32)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or not np.isfinite(cloud).all():
        raise ValueError('Đám mây điểm cần tọa độ Nx3 hữu hạn.')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        for x,y,z in cloud:f.write(f'{x:.6f} {y:.6f} {z:.6f}\n')
    return path


def depth_heatmap(depth_m, max_display_m=12):
    """Ảnh BGR chỉ dành cho nhà phát triển; đỏ là gần hơn / xanh là xa hơn / đen là chưa biết."""
    import cv2
    z=np.asarray(depth_m,dtype=np.float32)
    valid=np.isfinite(z)&(z>0)
    near=np.zeros(z.shape,np.uint8)
    near[valid]=(255*(1-np.clip(z[valid]/float(max_display_m),0,1))).astype('uint8')
    heat=cv2.applyColorMap(near,cv2.COLORMAP_TURBO)
    heat[~valid]=0
    return heat
