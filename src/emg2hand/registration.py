"""Compatibility alias for pose_studio.registration."""
import sys
from pose_studio import registration as _implementation

sys.modules[__name__] = _implementation
