"""Compatibility alias for pose_studio.geometry_viewer."""
import sys
from pose_studio import geometry_viewer as _implementation

sys.modules[__name__] = _implementation
