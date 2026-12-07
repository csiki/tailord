"""Run a python script / module with the GPU lock held (taken before any CUDA context exists).

    .venv/bin/python scripts/run_locked.py -m pytest tests/test_spec_qwen35.py -x -q
    .venv/bin/python scripts/run_locked.py scripts/some_script.py --arg ...
"""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    from oops.bench.gpu_lock import gpu_lock
    args = sys.argv[1:]
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        print("GPU lock acquired", flush=True)
        if args[0] == "-m":
            sys.argv = [args[1]] + args[2:]
            try:
                runpy.run_module(args[1], run_name="__main__", alter_sys=True)
            except SystemExit as e:
                code = e.code
            else:
                code = 0
        else:
            sys.argv = args
            code = 0
            try:
                runpy.run_path(args[0], run_name="__main__")
            except SystemExit as e:
                code = e.code
    sys.exit(code)


if __name__ == "__main__":
    main()
