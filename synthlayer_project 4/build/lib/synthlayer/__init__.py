"""SynthLayer: use cloud AI on sensitive tables without sending the real data."""
from .engine import PrivacyLayer, AskError
from .synth import SynthConfig

__all__ = ["PrivacyLayer", "SynthConfig", "AskError"]
__version__ = "0.1.0"
