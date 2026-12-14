from pathlib import Path


def test_pose_studio_entry_point_and_local_assets():
    ui = Path(__file__).resolve().parents[1] / "scripts" / "pose_studio_ui"
    page = (ui / "index.html").read_text(encoding="utf-8")
    for name in ("studio.js", "studio.css", "anatomy.js"):
        assert name in page
        assert (ui / name).stat().st_size > 0
