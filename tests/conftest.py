import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pytest

GPU_TEST_FILES = ("test_gpu_guard.py", "test_harness.py")


@pytest.fixture(autouse=True, scope="module")
def _hold_gpu_lock_for_gpu_tests(request):
    """GPU-touching test modules hold the shared GPU lock so they never disturb timed runs."""
    if os.environ.get("OOPS_TEST_NOLOCK") == "1":  # correctness-only run on a quality-only GPU (e.g. the A6000)
        yield
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "":  # any test that may touch the GPU
        from oops.bench.gpu_lock import gpu_lock
        with gpu_lock():
            yield
    else:
        yield
