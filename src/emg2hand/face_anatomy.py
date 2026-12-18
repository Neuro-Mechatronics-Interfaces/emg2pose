"""Compatibility alias for pose_studio.face_anatomy."""
import sys
from pose_studio import face_anatomy as _implementation

sys.modules[__name__] = _implementation
