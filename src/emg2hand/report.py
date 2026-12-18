"""Compatibility alias for pose_studio.report."""
import sys
from pose_studio import report as _implementation

sys.modules[__name__] = _implementation
