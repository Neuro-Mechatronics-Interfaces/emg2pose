"""Compatibility alias for pose_studio.hand_geometry."""
import sys
from pose_studio import hand_geometry as _implementation

sys.modules[__name__] = _implementation
