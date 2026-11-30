"""Hỗ trợ tùy chọn, không chặn luồng Pi I2C cho dấu hiệu hành lang và khoảng cách phía trước."""
import copy
import math
import threading
import time


class PiCorridorSensorWorker:
    """Đọc định kỳ VL53L1X/BNO055 hiện có trong luồng nền.

    Khởi động máy quay và bộ nhận diện không bao giờ phải chờ I2C khởi tạo. Giá trị
    cảm biến chỉ dùng để chẩn đoán cho tới khi vị trí lắp thực tế được hiệu chuẩn rõ ràng.
    """
    def __init__(self, config):
        self.config=dict(config or {})
        self.enabled=bool(self.config.get('enabled',True))
        self.period=1.0/max(1.0,min(25.0,float(self.config.get('poll_hz',10))))
        self.stale_after_s=float(self.config.get('stale_after_s',.5))
        self._stop=threading.Event()
        self._lock=threading.Lock()
        self._latest={'state':'DISABLED' if not self.enabled else 'STARTING',
                      'vl53l1x':{'state':'MISSING','distance_m':None,'fresh':False},
                      'bno055':{'state':'MISSING','quaternion_driver_order':None}}
        self._thread=None
        self.last_error=None

    def start(self):
        if self.enabled and self._thread is None:
            self._thread=threading.Thread(target=self._run,name='pi-corridor-sensors',daemon=True)
            self._thread.start()

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._latest)

    def _publish(self, state):
        with self._lock:
            self._latest=state

    def _run(self):
        period=self.period
        bus=tof=imu=None
        previous_q=None
        previous_at=None
        last_summary=None
        try:
            from tools.pi_sensor_stream import SensorSampler, close_sensors, open_sensors
        except Exception as exc:
            self.last_error=f'{type(exc).__name__}: {exc}'
            state={'state':'UNAVAILABLE','error':self.last_error}
            self._publish(state)
            print('PI_CORRIDOR_SENSORS',state,flush=True)
            return
        try:
            while not self._stop.is_set():
                try:
                    if int(self.config.get('i2c_bus',1)) != 1:
                        raise ValueError('Bộ kết nối cảm biến Python hiện chỉ hỗ trợ bus I2C 1 trên Pi.')
                    bus,tof,imu,errors=open_sensors(
                        int(str(self.config.get('vl53l1x_address','0x29')),0),
                        int(str(self.config.get('bno055_address','0x28')),0))
                    sampler=SensorSampler(tof,imu,self.stale_after_s)
                    if not tof and not imu:
                        summary={'state':'UNAVAILABLE','errors':errors}
                        self.last_error=str(errors)
                        self._publish(summary)
                        if summary!=last_summary:
                            print('PI_CORRIDOR_SENSORS',summary,flush=True)
                            last_summary=summary
                        for error in close_sensors(bus,tof).values():
                            print('PI_SENSOR_CLOSE_WARNING',error,flush=True)
                        bus=tof=imu=None
                        self._stop.wait(5.0)
                        continue
                    started=time.monotonic()
                    summary={'state':'READY' if not errors and tof is not None and imu is not None else 'PARTIAL',
                             'errors':errors,'mounting_calibrated':
                             bool(self.config.get('mounting_calibrated',False))}
                    self._publish(summary)
                    if summary!=last_summary:
                        print('PI_CORRIDOR_SENSORS',summary,flush=True)
                        last_summary=summary
                    next_at=started
                    while not self._stop.is_set():
                        now=time.monotonic()
                        raw=sampler.read(now)
                        orientation=raw.get('bno055',{})
                        q=orientation.get('quaternion_driver_order')
                        angular_rate=None
                        if q and previous_q and previous_at is not None and now>previous_at:
                            dot=abs(sum(float(a)*float(b) for a,b in zip(q,previous_q)))
                            qnorm=math.sqrt(sum(float(value)**2 for value in q))
                            pnorm=math.sqrt(sum(float(value)**2 for value in previous_q))
                            if qnorm>1e-6 and pnorm>1e-6:
                                cosine=max(-1.0,min(1.0,dot/(qnorm*pnorm)))
                                angular_rate=math.degrees(2*math.acos(cosine))/(now-previous_at)
                        if q:
                            previous_q=list(q)
                            previous_at=now
                        raw['state']='READY' if not errors and tof is not None and imu is not None else 'PARTIAL'
                        raw['mounting_calibrated']=bool(self.config.get('mounting_calibrated',False))
                        raw['front_tof_warning_enabled']=bool(
                            self.config.get('use_tof_for_front_warning',True))
                        raw['front_tof_warning_requires_mount_calibration']=True
                        raw['angular_rate_dps']=angular_rate
                        raw['initialization_errors']=errors
                        self._publish(raw)
                        self.last_error=None
                        next_at+=period
                        if next_at<now:
                            next_at=now+period
                        self._stop.wait(max(0.0,next_at-time.monotonic()))
                except Exception as exc:
                    self.last_error=f'{type(exc).__name__}: {exc}'
                    state={'state':'UNAVAILABLE','error':self.last_error,
                           'mounting_calibrated':bool(self.config.get('mounting_calibrated',False))}
                    self._publish(state)
                    if state!=last_summary:
                        print('PI_CORRIDOR_SENSORS',state,flush=True)
                        last_summary=state
                    for error in close_sensors(bus,tof).values():
                        print('PI_SENSOR_CLOSE_WARNING',error,flush=True)
                    bus=tof=imu=None
                    self._stop.wait(5.0)
        finally:
            for component,error in close_sensors(bus,tof).items():
                print('PI_SENSOR_CLOSE_WARNING',component,error,flush=True)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread=None


def calibrated_front_tof_assessment(assessment, snapshot, config):
    """Chỉ dùng ToF hướng trước khi dữ liệu còn mới và vị trí lắp đã hiệu chuẩn."""
    if not config.get('use_tof_for_front_warning',True):
        return assessment
    if not snapshot or not snapshot.get('mounting_calibrated',False):
        return assessment
    sensor=snapshot.get('vl53l1x') or {}
    if sensor.get('state') not in ('READY','CACHED'):
        return assessment
    try:
        distance=float(sensor.get('distance_m'))
        age=float(sensor.get('age_s'))
        threshold=float(config.get('front_tof_warning_m',.9))
    except (TypeError,ValueError):
        return assessment
    if not (math.isfinite(distance) and math.isfinite(age) and
            0.0<distance<=threshold and age<=float(config.get('stale_after_s',.5))):
        return assessment
    from .hazard_reliability import HazardAssessment
    return HazardAssessment('POSSIBLE_OBSTRUCTION','FRONT',
                            'VL53L1X_CALIBRATED_MOUNT','near range')
