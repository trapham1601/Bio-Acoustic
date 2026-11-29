"""Experimental visible-surface point cloud from single-frame metric depth.

Unprojecting a single image does NOT recover rear surfaces, complete shapes,
room geometry outside FOV, physical volume or traversable clearance.
"""
from pathlib import Path
import numpy as np


def unproject_visible_surface(depth_m, fx_px, fy_px, cx_px=None, cy_px=None, stride=4):
    """Camera xyz from pinhole geometry (x right, y down, z forward)."""
    depth=np.asarray(depth_m,dtype=np.float32)
    if depth.ndim!=2 or min(depth.shape)<2:raise ValueError('depth must be 2D')
    if not np.isfinite([fx_px,fy_px]).all() or fx_px<=0 or fy_px<=0:
        raise ValueError('positive calibrated focal lengths required')
    if int(stride)<1:raise ValueError('stride must be positive')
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
    """Write simple ASCII PLY with finite XYZ only; no claim of watertight mesh."""
    cloud=np.asarray(xyz,dtype=np.float32)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or not np.isfinite(cloud).all():
        raise ValueError('Point cloud needs finite Nx3 coordinates')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        for x,y,z in cloud:f.write(f'{x:.6f} {y:.6f} {z:.6f}\n')
    return path


def depth_heatmap(depth_m, max_display_m=12):
    """Developer-only BGR image; red nearer / green farther / black unknown."""
    import cv2
    z=np.asarray(depth_m,dtype=np.float32)
    valid=np.isfinite(z)&(z>0)
    near=np.zeros(z.shape,np.uint8)
    near[valid]=(255*(1-np.clip(z[valid]/float(max_display_m),0,1))).astype('uint8')
    heat=cv2.applyColorMap(near,cv2.COLORMAP_TURBO)
    heat[~valid]=0
    return heat
