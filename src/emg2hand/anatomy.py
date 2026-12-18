"""Compatibility alias for pose_studio.anatomy."""
import sys
from pose_studio import anatomy as _implementation

sys.modules[__name__] = _implementation
