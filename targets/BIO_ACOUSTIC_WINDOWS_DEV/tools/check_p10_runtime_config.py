"""Check P10/P10 Quality configuration schema without loading GPU models."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bioacoustic.config import validate_backend_contract


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/windows_p10_balanced.json')
    args=parser.parse_args()
    try:
        data=json.loads(Path(args.config).read_text(encoding='utf-8'))
        validate_backend_contract(data)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print('P10_CONFIG_CONTRACT_FAIL',type(exc).__name__,str(exc),flush=True)
        return 2
    print('P10_CONFIG_CONTRACT_PASS backend=',data['detector'].get('backend','yolov8_onnx'),
          'camera=',str(data['camera']['width'])+'x'+str(data['camera']['height']),
          'fps_target=',data['camera']['target_fps'],flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
