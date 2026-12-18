"""Compatibility alias for pose_studio.physics."""
import sys
from pose_studio import physics as _implementation

sys.modules[__name__] = _implementation
