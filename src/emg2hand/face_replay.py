"""Compatibility alias for pose_studio.face_replay."""
import sys
from pose_studio import face_replay as _implementation

sys.modules[__name__] = _implementation
