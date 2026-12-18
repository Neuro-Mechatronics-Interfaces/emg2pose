"""Compatibility alias for pose_studio.posture_demo."""
import sys
from pose_studio import posture_demo as _implementation

sys.modules[__name__] = _implementation
