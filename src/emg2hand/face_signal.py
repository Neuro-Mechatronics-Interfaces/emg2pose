"""Compatibility alias for pose_studio.face_signal."""
import sys
from pose_studio import face_signal as _implementation

sys.modules[__name__] = _implementation
