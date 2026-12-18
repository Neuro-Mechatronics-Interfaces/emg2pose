"""Compatibility alias for pose_studio.benchmark."""
import sys
from pose_studio import benchmark as _implementation

sys.modules[__name__] = _implementation
