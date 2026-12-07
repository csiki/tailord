"""OOpS reference model runner (PyTorch): ArchSpec -> nn.Module, HF weight loading/slicing, explicit state,
op registry for kernel substitution. See oops/model/model.py."""
from . import ref_ops  # noqa: F401  (registers the reference implementations)
from .model import HFCheckpoint, ModelConfig, OopsModel, Output
from .registry import available, register, select, use
from .state import GDNState, KVCache, ModelState

__all__ = ["OopsModel", "ModelConfig", "Output", "HFCheckpoint", "ModelState", "KVCache", "GDNState",
           "register", "select", "use", "available"]
