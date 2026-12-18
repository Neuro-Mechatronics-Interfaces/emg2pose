"""Compatibility alias for pose_studio.orientation_demo."""
import sys
from pose_studio import orientation_demo as _implementation

sys.modules[__name__] = _implementation
