"""Đọc khoảng cách thực từ VL53L1X và hướng thô từ BNO055 trên bus I2C của Pi."""
import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bioacoustic.report_paths import pi_report_path

TOF_INIT_TIMEOUT_S = 2.0


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_vector(value, size):
    try:
        if len(value) == size and all(finite_number(item) for item in value):
            return list(value)
    except TypeError:
        return None
    return None


class SensorSampler:
    """Ghi rõ tuổi mẫu thu được và ngừng tái sử dụng khoảng cách điểm đơn đã cũ."""

    def __init__(self, tof=None, imu=None, stale_after_s=.5):
        self.tof = tof
        self.imu = imu
        self.stale_after_s = float(stale_after_s)
        self.last_range_m = None
        self.last_range_at = None

    def read(self, now=None):
        now = time.monotonic() if now is None else float(now)
        distance = {'state': 'MISSING', 'distance_m': None, 'fresh': False, 'age_s': None}
        orientation = {'state': 'MISSING', 'euler_degrees_driver_order': None,
                       'quaternion_driver_order': None, 'calibration_sys_gyro_accel_mag': None}
        if self.tof is not None:
            try:
                fresh = bool(self.tof.data_ready)
                if fresh:
                    try:
                        centimeters = self.tof.distance
                    finally:
                        self.tof.clear_interrupt()
                    valid = finite_number(centimeters) and 0 < centimeters <= 400
                    self.last_range_m = float(centimeters) / 100 if valid else None
                    self.last_range_at = now if valid else None
                age = None if self.last_range_at is None else max(0., now - self.last_range_at)
                usable = self.last_range_m is not None and age is not None and age <= self.stale_after_s
                distance = {'state': ('READY' if fresh else 'CACHED') if usable else 'UNAVAILABLE',
                            'distance_m': self.last_range_m if usable else None,
                            'fresh': fresh and usable, 'age_s': age}
            except Exception as exc:
                self.last_range_m = self.last_range_at = None
                distance['state'] = 'ERROR'
                distance['error'] = f'{type(exc).__name__}: {exc}'
        if self.imu is not None:
            try:
                angles = finite_vector(self.imu.euler, 3)
                quaternion = finite_vector(self.imu.quaternion, 4)
                calibration = finite_vector(self.imu.calibration_status, 4)
                orientation = {'state': 'READY' if angles is not None and quaternion is not None else 'UNAVAILABLE',
                               'euler_degrees_driver_order': angles,
                               'quaternion_driver_order': quaternion,
                               'calibration_sys_gyro_accel_mag': calibration,
                               'calibrated': bool(self.imu.calibrated)}
            except Exception as exc:
                orientation['state'] = 'ERROR'
                orientation['error'] = f'{type(exc).__name__}: {exc}'
        return {'acquired_monotonic_s': now, 'vl53l1x': distance, 'bno055': orientation,
                'mounting_calibrated': False, 'object_distance_fusion': 'NOT_CALIBRATED',
                'range_scope': 'Chỉ trường nhìn của VL53L1X.'}


def close_sensors(bus, tof):
    errors = {}
    if tof is not None:
        try:
            tof.stop_ranging()
        except Exception as exc:
            errors['vl53l1x'] = f'{type(exc).__name__}: {exc}'
    if bus is not None:
        try:
            bus.deinit()
        except Exception as exc:
            errors['i2c_bus'] = f'{type(exc).__name__}: {exc}'
    return errors


def open_tof(bus, address):
    import adafruit_vl53l1x

    class BoundedVL53L1X(adafruit_vl53l1x.VL53L1X):
        # Trình điều khiển 1.2.9 kiểm tra data_ready khi khởi tạo. Giới hạn thời gian kiểm tra đó
        # đồng thời giữ nguyên cách khởi tạo trình điều khiển và hoạt động đọc thông thường.
        def __init__(self, bus, address):
            self._ready_deadline = time.monotonic() + TOF_INIT_TIMEOUT_S
            self._ranging_started = False
            try:
                super().__init__(bus, address=address)
            except (Exception, KeyboardInterrupt):
                if self._ranging_started:
                    close_sensors(None, self)
                raise
            finally:
                self._ready_deadline = None

        def start_ranging(self):
            self._ranging_started = True
            super().start_ranging()

        def stop_ranging(self):
            super().stop_ranging()
            self._ranging_started = False

        @property
        def data_ready(self):
            ready = super().data_ready
            if not ready and self._ready_deadline is not None and time.monotonic() >= self._ready_deadline:
                raise TimeoutError(f'VL53L1X chưa sẵn sàng sau {TOF_INIT_TIMEOUT_S:g} giây kể từ khi khởi tạo')
            return ready

    tof = BoundedVL53L1X(bus, address=address)
    try:
        tof.distance_mode = 2
        tof.timing_budget = 100
        tof.start_ranging()
    except (Exception, KeyboardInterrupt):
        close_sensors(None, tof)
        raise
    return tof


def open_sensors(tof_address, imu_address):
    import board

    bus = board.I2C()  # GPIO2 là SDA, GPIO3 là SCL; bus I2C số 1 trên Raspberry Pi.
    tof = imu = None
    errors = {}
    try:
        try:
            tof = open_tof(bus, tof_address)
        except Exception as exc:
            errors['vl53l1x'] = f'{type(exc).__name__}: {exc}'
        try:
            import adafruit_bno055

            imu = adafruit_bno055.BNO055_I2C(bus, address=imu_address)
        except Exception as exc:
            errors['bno055'] = f'{type(exc).__name__}: {exc}'
    except KeyboardInterrupt:
        close_sensors(bus, tof)
        raise
    return bus, tof, imu, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=60)
    parser.add_argument('--hz', type=float, default=10)
    parser.add_argument('--stale-after', type=float, default=.5)
    parser.add_argument('--tof-address', type=lambda value: int(value, 0), default=0x29)
    parser.add_argument('--imu-address', type=lambda value: int(value, 0), default=0x28)
    parser.add_argument('--out', type=Path, default=pi_report_path('pi_sensor_stream.jsonl'))
    args = parser.parse_args()
    if not 1 <= args.duration <= 7200 or not 1 <= args.hz <= 25 or not .1 <= args.stale_after <= 2:
        parser.error('duration phải từ 1 đến 7200 giây, hz từ 1 đến 25 và stale-after từ 0,1 đến 2 giây.')
    if not all(0x08 <= value <= 0x77 for value in (args.tof_address, args.imu_address)):
        parser.error('Địa chỉ I2C phải nằm trong khoảng 0x08 đến 0x77.')
    if args.tof_address == args.imu_address:
        parser.error('VL53L1X và BNO055 phải có địa chỉ I2C khác nhau.')
    if sys.platform != 'linux':
        print(json.dumps({'state': 'BLOCKED', 'reason': 'Phần cứng I2C Pi thật cần Linux'}))
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('pi-sensor-stream')
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(args.out, maxBytes=4_000_000, backupCount=2, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)
    bus = tof = None
    failures = 0
    unavailable = 0
    exit_status = 2
    try:
        opening = time.monotonic()
        bus, tof, imu, errors = open_sensors(args.tof_address, args.imu_address)
        start_record = {'kind': 'START', 'state': 'PARTIAL' if errors else 'OPENED',
                        'errors': errors, 'bus': 1, 'tof_address': hex(args.tof_address),
                        'imu_address': hex(args.imu_address), 'timing_budget_ms': 100,
                        'initialization_elapsed_s': round(time.monotonic() - opening, 4),
                        'physical_calibration': 'NOT_TESTED'}
        logger.info('%s', json.dumps(start_record))
        print(json.dumps(start_record), flush=True)
        sampler = SensorSampler(tof, imu, args.stale_after)
        started = time.monotonic()
        deadline = started + args.duration
        next_sample = started
        period = 1 / args.hz
        gap_limit = max(args.stale_after, 2 * period)
        samples = skipped = gaps = 0
        first_sample = previous_sample = None
        maximum_gap = 0.0
        observed = set()
        while (acquired_at := time.monotonic()) < deadline:
            late = acquired_at - next_sample
            if late >= period:
                skipped += int(late / period)
                next_sample = acquired_at  # Tính lại mốc sau khi bị trễ thay vì phát dồn nhiều sự kiện.
            if previous_sample is not None:
                gap = acquired_at - previous_sample
                maximum_gap = max(maximum_gap, gap)
                gaps += int(gap > gap_limit)
            else:
                first_sample = acquired_at
            previous_sample = acquired_at
            record = sampler.read(now=acquired_at)
            samples += 1
            if record['vl53l1x']['state'] == 'READY':
                observed.add('vl53l1x')
            if record['bno055']['state'] == 'READY':
                observed.add('bno055')
            if (record['vl53l1x']['state'] not in {'READY', 'CACHED'} or
                    record['bno055']['state'] != 'READY'):
                unavailable += 1
                if time.monotonic() - started >= args.stale_after:
                    failures += 1
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            logger.info('%s', line)
            print(line, flush=True)
            next_sample += period
            time.sleep(max(0., min(next_sample, deadline) - time.monotonic()))
        if previous_sample is not None:
            tail_gap = deadline - previous_sample
            maximum_gap = max(maximum_gap, tail_gap)
            gaps += int(tail_gap > gap_limit)
        observed_hz = (samples - 1) / (previous_sample - first_sample) if samples > 1 else None
        summary = {'kind': 'SUMMARY', 'samples': samples, 'unavailable_or_error_samples': unavailable,
                   'requested_hz': args.hz, 'observed_hz': observed_hz,
                   'skipped_sample_slots': skipped, 'sample_gaps_over_limit': gaps,
                   'sample_gap_limit_s': gap_limit, 'maximum_sample_gap_s': maximum_gap,
                   'unavailable_after_initial_grace': failures,
                   'devices_with_data': sorted(observed),
                   'initialization_errors': errors, 'hardware_calibration': 'NOT_TESTED'}
        logger.info('%s', json.dumps(summary))
        print(json.dumps(summary), flush=True)
        exit_status = 2 if errors or failures or gaps or len(observed) != 2 else 0
    except KeyboardInterrupt:
        exit_status = 130
    except Exception as exc:
        event = {'kind': 'ERROR', 'state': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'}
        logger.error('%s', json.dumps(event))
        print(json.dumps(event), flush=True)
    finally:
        for component, error in close_sensors(bus, tof).items():
            line = json.dumps({'kind': 'STOP_ERROR', 'state': 'FAIL',
                               'component': component, 'error': error})
            logger.error('%s', line)
            print(line, flush=True)
            if exit_status == 0:
                exit_status = 2
        logger.removeHandler(handler)
        handler.close()
    return exit_status


if __name__ == '__main__':
    raise SystemExit(main())
