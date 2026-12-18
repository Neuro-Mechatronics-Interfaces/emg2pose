"""Compatibility alias for pose_studio.observation."""
import sys
from pose_studio import observation as _implementation

sys.modules[__name__] = _implementation
