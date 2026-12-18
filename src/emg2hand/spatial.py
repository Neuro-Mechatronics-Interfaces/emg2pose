"""Compatibility alias for pose_studio.spatial."""
import sys
from pose_studio import spatial as _implementation

sys.modules[__name__] = _implementation
