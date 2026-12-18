"""Compatibility alias for pose_studio.face_grids."""
import sys
from pose_studio import face_grids as _implementation

sys.modules[__name__] = _implementation
