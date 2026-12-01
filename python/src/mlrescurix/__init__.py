"""MLRescurix v4: Autonomous Kaggle-Grandmaster ML Engineering & Handoff Harness."""

from .config import MLRescurixConfig, load_config
from .rust_bridge import RustHarnessBridge

__version__ = "0.4.0a1"
__all__ = ["MLRescurixConfig", "RustHarnessBridge", "load_config", "__version__"]
