"""Make the upstream UNIC package importable without modifying it.

Every UNIC_Q4 entry point imports this module FIRST. It prepends the sibling
UNIC/ directory to sys.path so that `import models`, `import util`,
`import datasets` resolve to the original UNIC code, exactly as they do when
running upstream main.py from inside UNIC/.

The UNIC root can be overridden with the UNIC_ROOT environment variable
(used by the Modal app, where the code lands under /repo).
"""
import os
import sys
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parent.parent / "UNIC"
UNIC_ROOT = Path(os.environ.get("UNIC_ROOT", str(_DEFAULT))).resolve()

if not UNIC_ROOT.is_dir():
    raise RuntimeError(
        f"UNIC root not found at {UNIC_ROOT}. "
        "Set the UNIC_ROOT env var to the directory that contains main.py/models/util."
    )

if str(UNIC_ROOT) not in sys.path:
    sys.path.insert(0, str(UNIC_ROOT))


def _shim_torch_private_apis():
    """Compatibility shims for private torch APIs the upstream code relies on.

    UNIC was written against torch ~1.7. `models/attention.py` imports
    `_LinearWithBias`, removed in torch 1.8. In 1.7 it was exactly
    nn.Linear with bias=True (used for MultiheadAttention.out_proj), so we
    re-register an equivalent class instead of modifying upstream code.
    """
    import torch.nn.modules.linear as _linear_mod

    if not hasattr(_linear_mod, "_LinearWithBias"):
        class _LinearWithBias(_linear_mod.Linear):
            def __init__(self, in_features: int, out_features: int) -> None:
                super().__init__(in_features, out_features, bias=True)

        _linear_mod._LinearWithBias = _LinearWithBias

    # torch._overrides was renamed to torch.overrides in torch 1.8
    # (attention.py does: from torch._overrides import has_torch_function, ...)
    if "torch._overrides" not in sys.modules:
        import torch.overrides
        sys.modules["torch._overrides"] = torch.overrides


_shim_torch_private_apis()
