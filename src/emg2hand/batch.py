"""Compatibility alias for pose_studio.batch."""
import sys
from pose_studio import batch as _implementation

sys.modules[__name__] = _implementation
