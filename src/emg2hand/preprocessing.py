"""Compatibility alias for pose_studio.preprocessing."""
import sys
from pose_studio import preprocessing as _implementation

sys.modules[__name__] = _implementation
