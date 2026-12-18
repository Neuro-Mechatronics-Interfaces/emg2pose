"""Compatibility alias for pose_studio.decoders."""
import sys
from pose_studio import decoders as _implementation

sys.modules[__name__] = _implementation
