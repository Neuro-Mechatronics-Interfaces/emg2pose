"""Compatibility alias for pose_studio.playback."""
import sys
from pose_studio import playback as _implementation

sys.modules[__name__] = _implementation
