"""Âm hiệu cảnh báo hai kênh độc lập; vẫn nghe được khi TTS bị trễ.

Các âm này báo *nghi có nguy cơ* hoặc *không thể nhận thức*, không khẳng định
đã xác minh có tường hay đo được khoảng cách va chạm. Đây KHÔNG phải âm thanh nhận diện vật thể.
"""
import numpy as np

VALID={'POSSIBLE_OBSTRUCTION','PERCEPTION_UNAVAILABLE','UNCERTAIN'}
DIRECTIONS={'FRONT','LEFT','RIGHT','UNKNOWN'}


def warning_wave(status, direction, first_sample, count, sample_rate=48000):
    if status not in VALID or direction not in DIRECTIONS:
        raise ValueError('Trạng thái hoặc hướng cảnh báo hình ảnh không hợp lệ.')
    if count <= 0 or sample_rate < 8000:
        raise ValueError('Tham số dạng sóng không hợp lệ.')
    if status=='UNCERTAIN':
        return np.zeros((count,2),np.float32)  # Không có nghĩa là xác nhận khoảng trống an toàn.
    # Xung âm đặc trưng lặp lại, tách biệt với bản thu vật thể. Không tạo tiếng đột ngột lớn.
    period=1.6 if status=='POSSIBLE_OBSTRUCTION' else 4.0
    duration=.22 if status=='POSSIBLE_OBSTRUCTION' else .28
    spacing=.36 if status=='POSSIBLE_OBSTRUCTION' else .50
    freq=630.0 if status=='POSSIBLE_OBSTRUCTION' else 285.0
    t=(np.arange(count,dtype=np.float64)+first_sample)/sample_rate
    phase=np.mod(t,period)
    signal=np.zeros(count,dtype=np.float64)
    for beginning in (0.0,spacing):
        dt=phase-beginning
        active=(dt>=0)&(dt<duration)
        env=np.sin(np.pi*np.clip(dt/duration,0,1))**2
        signal+=active*env*np.sin(2*np.pi*freq*dt)
    amp=.13 if status=='POSSIBLE_OBSTRUCTION' else .095
    lr={'LEFT':(1.,.38),'RIGHT':(.38,1.),'FRONT':(1.,1.),'UNKNOWN':(1.,1.)}[direction]
    return (signal[:,None]*amp*np.asarray(lr,dtype=np.float64)).astype(np.float32)
