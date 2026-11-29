"""Conservative hypothesis about dense visual obstructions in a *relative* depth map.

This is NOT wall segmentation, distance measurement, collision avoidance or
free-space certification. A NO_INDICATION result is never a 'path clear' result.
The only safe intended use is supervised engineering diagnostics.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class PathObservation:
    status: str               # POSSIBLE_OBSTRUCTION, NO_INDICATION, UNKNOWN
    direction: str            # FRONT, LEFT, RIGHT, UNKNOWN
    near_fraction: Optional[float]
    source: str = 'RELATIVE_DEPTH_UNCALIBRATED'


@dataclass(frozen=True)
class CorridorObservation:
    status: str               # PAIRED_SIDE_SURFACES_CANDIDATE, UNKNOWN
    left_contrast: Optional[float]
    right_contrast: Optional[float]
    supporting_bands: int = 0
    source: str = 'RELATIVE_DEPTH_UNCALIBRATED'


def corridor_hypothesis(depth_map, *, orientation_rate_dps=None,
                        max_orientation_rate_dps=18.0):
    """Look for near-looking surfaces on both sides and a farther centre.

    This is a perspective cue only; relative depth has no metric units and
    cannot prove that the centre is free or calculate corridor width.
    """
    if depth_map is None:
        return CorridorObservation('UNKNOWN', None, None)
    a=np.asarray(depth_map,dtype=np.float32)
    if a.ndim!=2 or min(a.shape)<32:
        return CorridorObservation('UNKNOWN',None,None)
    finite=np.isfinite(a)
    if float(np.mean(finite))<.85:
        return CorridorObservation('UNKNOWN',None,None)
    values=a[finite]
    if (not np.all((values>=-1e-5)&(values<=1+1e-5)) or
            float(np.percentile(values,95)-np.percentile(values,5))<.1):
        return CorridorObservation('UNKNOWN',None,None)
    if orientation_rate_dps is not None:
        if (not np.isfinite(orientation_rate_dps) or
                float(orientation_rate_dps)>max_orientation_rate_dps):
            return CorridorObservation('UNKNOWN',None,None)
    h,w=a.shape
    contrasts=[]
    for y0,y1 in ((.27,.39),(.40,.52),(.53,.65)):
        ya,yb=int(h*y0),int(h*y1)
        left=a[ya:yb,int(w*.08):int(w*.36)]
        centre=a[ya:yb,int(w*.40):int(w*.60)]
        right=a[ya:yb,int(w*.64):int(w*.92)]
        if min(left.size,centre.size,right.size)==0:
            continue
        if min(float(np.mean(np.isfinite(tile))) for tile in (left,centre,right))<.85:
            continue
        left_near=float(np.nanmedian(left));centre_near=float(np.nanmedian(centre))
        right_near=float(np.nanmedian(right))
        contrasts.append((left_near-centre_near,right_near-centre_near,
                          left_near,right_near,centre_near))
    if len(contrasts)<2:
        return CorridorObservation('UNKNOWN',None,None)
    supporting=[row for row in contrasts
                if row[0]>=.08 and row[1]>=.08 and row[2]>=.58 and row[3]>=.58 and row[4]<.92]
    left=float(np.median([row[0] for row in contrasts]))
    right=float(np.median([row[1] for row in contrasts]))
    if len(supporting)<2:
        return CorridorObservation('UNKNOWN',left,right,len(supporting))
    return CorridorObservation('PAIRED_SIDE_SURFACES_CANDIDATE',left,right,len(supporting))


def depth_obstruction_hypothesis(depth_map, *, high_closeness=0.72,
                                 min_fraction=0.58, min_valid_ratio=0.85):
    """Inspect upper/mid camera regions for a large apparently near surface.

    A floor tends to appear near in the *bottom* of the image; hence the bottom
    quarter is excluded. Corners outside the FOV may be missed. A flat map is
    UNKNOWN, not evidence of a safe corridor. Absolute closeness is meaningless
    because Depth Anything V2 is per-frame normalized.
    """
    if depth_map is None:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    a = np.asarray(depth_map, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] < 24 or a.shape[1] < 24:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    finite = np.isfinite(a)
    if np.mean(finite) < min_valid_ratio:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    valid = a[finite]
    if not np.all((valid >= -1e-5) & (valid <= 1+1e-5)):
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    if float(np.percentile(valid, 95) - np.percentile(valid, 5)) < 0.1:
        return PathObservation('UNKNOWN', 'UNKNOWN', None)
    h, w = a.shape
    # This does not identify ground, floor, wall, doorways or actual clearance.
    y0, y1 = int(h * .24), int(h * .64)
    zones = {'FRONT': (.39, .61), 'LEFT': (.16, .39), 'RIGHT': (.61, .84)}
    fractions = {}
    for direction, (x0, x1) in zones.items():
        tile=a[y0:y1, int(w*x0):int(w*x1)]
        valid_pixels=np.isfinite(tile)
        if not tile.size or float(np.mean(valid_pixels))<min_valid_ratio:
            fractions[direction]=0.0
        else:
            fractions[direction]=float(np.mean(tile[valid_pixels]>=high_closeness))
    # Prefer centre first; a side 'corner' is only a *possible* side obstruction.
    for direction in ('FRONT','LEFT','RIGHT'):
        if fractions[direction]>=min_fraction:
            return PathObservation('POSSIBLE_OBSTRUCTION',direction,fractions[direction])
    return PathObservation('NO_INDICATION','UNKNOWN',max(fractions.values()))


class PathObstructionMonitor:
    """Debounce noisy guesses; never upgrades an uncertain result to CLEAR."""
    def __init__(self, required_frames=2):
        if required_frames < 1: raise ValueError('required_frames must be positive')
        self.required_frames=int(required_frames)
        self.last_key=None
        self.count=0
        self.current=PathObservation('UNKNOWN','UNKNOWN',None)

    def update(self, depth_map):
        obs=depth_obstruction_hypothesis(depth_map)
        key=(obs.status,obs.direction)
        self.count=self.count+1 if key==self.last_key else 1
        self.last_key=key
        if obs.status=='POSSIBLE_OBSTRUCTION' and self.count<self.required_frames:
            self.current=PathObservation('UNKNOWN','UNKNOWN',None)
        else:
            self.current=obs
        return self.current

    def invalidate(self):
        self.last_key=None
        self.count=0
        self.current=PathObservation('UNKNOWN','UNKNOWN',None)
        return self.current


def path_speech(observation):
    """Never describes a wall as identified or asserts a free path."""
    if observation.status == 'POSSIBLE_OBSTRUCTION':
        where={'FRONT':'phía trước','LEFT':'bên trái','RIGHT':'bên phải'}.get(observation.direction,'gần camera')
        return f'Có thể có vật cản {where}. Không xác định được khoảng cách. Hãy dừng và kiểm tra bằng gậy.'
    return None
