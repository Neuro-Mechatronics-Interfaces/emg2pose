"""Lightweight package API, including historical Studio server imports."""

__version__ = "0.4.0"


def __getattr__(name):
    # Older callers imported these from scripts/pose_studio.py. Keep the
    # optional desktop stack out of ordinary research and CLI imports.
    if name in {"main", "serve", "LiveUpperBody", "MODELS", "CAMERA", "SAVED_STREAM",
                "movement_scene", "studio_script", "load_arm_recording", "myo_sim"}:
        from .studio_gui import load_server
        return getattr(load_server(), name)
    raise AttributeError(name)
