"""Compatibility alias for pose_studio.io."""
import sys
from pose_studio import io as _implementation

sys.modules[__name__] = _implementation
