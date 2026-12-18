"""Compatibility alias for pose_studio.blackout_selection."""
import sys
from pose_studio import blackout_selection as _implementation

sys.modules[__name__] = _implementation
