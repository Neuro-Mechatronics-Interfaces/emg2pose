"""Compatibility alias for pose_studio.orientation."""
import sys
from pose_studio import orientation as _implementation

sys.modules[__name__] = _implementation
