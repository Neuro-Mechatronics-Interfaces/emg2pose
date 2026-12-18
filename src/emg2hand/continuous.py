"""Compatibility alias for pose_studio.continuous."""
import sys
from pose_studio import continuous as _implementation

sys.modules[__name__] = _implementation
