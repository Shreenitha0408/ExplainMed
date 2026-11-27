"""ExplainMed: an explainability audit of a chest X-ray pneumonia classifier."""
import torch as _torch

_torch.set_flush_denormal(True)  # avoids large CPU slowdowns from denormal floats
__version__ = "0.1.0"
