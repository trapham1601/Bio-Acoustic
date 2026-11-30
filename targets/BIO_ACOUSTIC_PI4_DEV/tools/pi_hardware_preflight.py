"""Đo cấu hình Pi 4 dự kiến và ghi lại phần cứng còn thiếu, không chứng nhận hệ thống."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bioacoustic.pi_hardware import read_pi_emulation_indicators
from bioacoustic.report_paths import pi_report_path

CONFIG = ROOT / 'configs' / 'raspberry_pi_4.json'


def read_text(path):
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace').strip('\x00\n')
    except OSError:
        return None


def run_command(args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=6)
        return {'exit': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': str(exc)}


def package_bytes(root):
    count = total = 0
    for path in root.rglob('*'):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
            count += 1
    return {'files': count, 'bytes': total}


def i2c_identity(bus_id=1):
    try:
        from smbus2 import SMBus, i2c_msg
    except ImportError:
        return {'state': 'NOT_TESTED', 'reason': 'smbus2 missing'}
    try:
        with SMBus(bus_id) as bus:
            results = {}
            for address in (0x28, 0x29):
                try:
                    chip = bus.read_byte_data(address, 0x00)
                    results[f'0x{address:02x}'] = {'chip_id': chip, 'bno055_identified': chip == 0xA0}
                except OSError as exc:
                    results[f'0x{address:02x}'] = {'error': str(exc)}
            try:
                if results['0x29'].get('bno055_identified'):
                    return {'state': 'BLOCKED', 'bus': bus_id, 'devices': results,
                            'reason': 'BNO055 đang dùng địa chỉ mặc định 0x29 của VL53L1X; hãy cấu hình BNO055 ở địa chỉ 0x28.'}
                register = i2c_msg.write(0x29, [0x01, 0x0F])
                value = i2c_msg.read(0x29, 2)
                bus.i2c_rdwr(register, value)
                sensor_id = list(value)
                results['vl53l1x'] = {'address': '0x29', 'model_id_bytes': sensor_id,
                                      'identified': sensor_id == [0xEA, 0xCC]}
            except OSError as exc:
                results['vl53l1x'] = {'error': str(exc)}
        return {'state': 'IDENTITY_PROBE_ONLY', 'bus': bus_id, 'devices': results,
                'range_measurements': 'NOT_TESTED', 'orientation_calibration': 'NOT_TESTED'}
    except OSError as exc:
        return {'state': 'BLOCKED', 'error': str(exc)}


def system_info(config):
    model = read_text('/proc/device-tree/model')
    meminfo = read_text('/proc/meminfo') or ''
    memory_kib = next((int(line.split()[1]) for line in meminfo.splitlines()
                       if line.startswith('MemTotal:')), None)
    identity = (sys.platform == 'linux' and platform.machine().lower() in ('aarch64', 'arm64')
                and model is not None and 'Raspberry Pi 4' in model)
    footprint = package_bytes(ROOT)
    required = ['assets/yolov8n.onnx', 'assets/hrtf.sofa', 'models/depth_anything_v2_small.onnx',
                'models/vi_VN-vais1000-medium.onnx', 'models/vi_VN-vais1000-medium.onnx.json',
                'assets/real_sounds/wood_knock.wav', 'assets/real_sounds/fan_wind.wav']
    assets = {name: (ROOT / name).is_file() for name in required}
    imports = {name: importlib.util.find_spec(name) is not None
               for name in ('numpy', 'scipy', 'cv2', 'h5py', 'onnxruntime', 'sounddevice', 'soundfile')}
    temp = read_text('/sys/class/thermal/thermal_zone0/temp')
    return {'platform': platform.platform(), 'machine': platform.machine(), 'python': sys.version,
            'board_model': model, 'target_pi4_identity': identity,
            'emulation_indicators': read_pi_emulation_indicators() if sys.platform == 'linux' else [],
            'memory_total_kib': memory_kib,
            'memory_4gb_target': memory_kib is not None and 3_000_000 <= memory_kib <= 4_500_000,
            'temperature_c': int(temp) / 1000 if temp and temp.isdigit() else None,
            'throttling': run_command(['vcgencmd', 'get_throttled']),
            'free_bytes': shutil.disk_usage(ROOT).free,
            'project_footprint': footprint, 'storage_budget_bytes': config['storage']['budget_bytes'],
            'storage_within_budget': footprint['bytes'] <= config['storage']['budget_bytes'],
            'importable_modules': imports, 'assets_present': assets,
            'piper_python_present': (ROOT / '.venv-piper/bin/python').is_file()}


def capture_sample(cv2, cap, seconds):
    from bioacoustic.camera_utils import frame_health

    frames = []
    sizes = set()
    count = failed = blank = duplicates = 0
    previous = None
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        ok, frame = cap.read()
        if not ok or frame is None:
            failed += 1
            time.sleep(.01)
            continue
        count += 1
        sizes.add(tuple(frame.shape[:2][::-1]))
        blank += int(frame_health(frame)['suspected_blank_or_dark'])
        key = hashlib.blake2s(frame[::8, ::8].tobytes()).digest()
        duplicates += key == previous
        previous = key
        frames.append(frame)
        if len(frames) > 2:
            frames.pop(0)
    elapsed = time.perf_counter() - started
    fresh_fps = (count - duplicates) / elapsed
    return frames, {'seconds': elapsed, 'frames': count, 'fps': count / elapsed,
                    'fresh_fps': fresh_fps, 'failed_reads': failed, 'blank_frames': blank,
                    'consecutive_duplicates': duplicates, 'observed_wh': sorted(sizes),
                    'capture_720p30_gate': (sizes == {(1280, 720)} and count > 0
                                           and failed == 0 and blank == 0 and fresh_fps >= 27)}


def measure_pipeline(cfg, seconds):
    import cv2
    import numpy as np
    from bioacoustic.camera_utils import request_camera_mode, actual_camera_mode, capture_backend
    from bioacoustic.detector import YoloDetector
    from bioacoustic.depth import MonocularDepthONNX

    det = cfg['detector']
    detector = YoloDetector(det['model'], ['CPUExecutionProvider'], det['confidence'], det['iou'])
    dp = cfg['depth']
    depth = (MonocularDepthONNX(dp['model'], ['CPUExecutionProvider'], dp['input_width'],
                               dp['input_height'], dp['near_is_large'], dp['model_family'])
             if dp.get('enabled') else None)
    cap = cv2.VideoCapture(cfg['camera']['device'], capture_backend(cv2, cfg['camera']['backend']))
    try:
        if not cap.isOpened():
            return {'state': 'FAIL', 'error': 'Không thể mở máy quay.'}
        request_camera_mode(cap, cfg['camera'], cv2)
        frames, capture = capture_sample(cv2, cap, seconds)
        if not frames or not capture['capture_720p30_gate']:
            return {'state': 'FAIL', 'camera': capture, 'error': 'Kiểm định máy quay không đạt.'}
        mode = actual_camera_mode(cap, cv2)
    finally:
        cap.release()

    latency = []
    depth_ms = []
    labels = set()
    for _ in range(3):
        detector.detect(frames[-1])
    started = time.perf_counter()
    count = 0
    next_depth = started
    while time.perf_counter() - started < seconds:
        tick = time.perf_counter()
        observations = detector.detect(frames[count % len(frames)])
        labels.update(item.class_name for item in observations)
        latency.append((time.perf_counter() - tick) * 1000)
        count += 1
        if depth is not None and time.perf_counter() >= next_depth:
            tick = time.perf_counter()
            result = depth.infer(frames[-1])
            if not np.isfinite(result).any():
                raise RuntimeError('Kết quả độ sâu không chứa giá trị hữu hạn.')
            depth_ms.append((time.perf_counter() - tick) * 1000)
            next_depth = time.perf_counter() + 1 / dp['update_hz']
    elapsed = time.perf_counter() - started
    fps = count / elapsed
    return {'state': 'MEASURED', 'kind': 'thu hình bằng máy quay rồi phát lại bằng CPU',
            'camera': capture, 'actual_mode': mode,
            'detector_replay_seconds': elapsed, 'detector_frames': count, 'detector_fps': fps,
            'detector_p50_ms': float(np.percentile(latency, 50)),
            'detector_p95_ms': float(np.percentile(latency, 95)),
            'depth_inferences': len(depth_ms), 'depth_latency_ms': depth_ms,
            'labels_observed': sorted(labels),
            'detector_30fps_gate': bool(fps >= 30 and np.percentile(latency, 95) <= 1000 / 30),
            'full_live_audio_and_preview': 'NOT_TESTED'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--out', type=Path, default=pi_report_path('pi4_hardware_preflight.json'))
    parser.add_argument('--system-only', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--seconds', type=float, default=10)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 7200:
        parser.error('--seconds phải nằm trong khoảng từ 1 đến 7200.')
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    info = system_info(cfg)
    report = {'system': info, 'capabilities': cfg['capabilities'],
              'inference_30fps': 'NOT_TESTED', 'soak_2h': 'NOT_TESTED',
              'international_assessment': 'NOT_TESTED',
              'release': 'BỊ CHẶN - đang chờ phần cứng đích và số đo các chức năng bắt buộc'}
    if sys.platform == 'linux':
        report['uvc_modes'] = run_command(['v4l2-ctl', '--device', f"/dev/video{cfg['camera']['device']}", '--list-formats-ext'])
        report['alsa_outputs'] = run_command(['aplay', '-l'])
        if not args.system_only:
            report['sensors'] = i2c_identity(cfg.get('sensors', {}).get('i2c_bus', 1))
    if args.probe:
        if info['emulation_indicators']:
            report['probe'] = {'state': 'BLOCKED', 'reason': 'QEMU devices identified',
                               'emulation_indicators': info['emulation_indicators']}
        elif not info['target_pi4_identity']:
            report['probe'] = {'state': 'BLOCKED', 'reason': 'Máy này không phải Raspberry Pi 4 64-bit.'}
        else:
            try:
                from bioacoustic.config import read_config
                report['probe'] = measure_pipeline(read_config(args.config), args.seconds)
            except Exception as exc:
                report['probe'] = {'state': 'FAIL', 'error': f'{type(exc).__name__}: {exc}'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ready = (info['target_pi4_identity'] and not info['emulation_indicators'] and
             info['memory_4gb_target'] and info['storage_within_budget'] and
             all(info['importable_modules'].values()) and all(info['assets_present'].values()) and
             info['piper_python_present'])
    if args.probe:
        return 0 if ready and report['probe'].get('detector_30fps_gate') else 2
    return 0 if ready else 2


if __name__ == '__main__':
    raise SystemExit(main())
