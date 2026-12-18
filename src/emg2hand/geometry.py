"""Compatibility alias for pose_studio.geometry."""
import sys
from pose_studio import geometry as _implementation

sys.modules[__name__] = _implementation
