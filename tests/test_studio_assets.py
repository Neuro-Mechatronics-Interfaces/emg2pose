from pathlib import Path


def test_pose_studio_entry_point_and_local_assets():
    ui = Path(__file__).resolve().parents[1] / "scripts" / "pose_studio_ui"
    page = (ui / "index.html").read_text(encoding="utf-8")
    assert ">Streamed</button>" in page
    assert "Stream connection" in page
    assert "MAVIS" not in page
    for name in ("studio.js", "studio.css"):
        assert name in page
    for name in ("studio.js", "studio.css", "anatomy.js", "settings.js", "garment.js", "avatars.js"):
        assert (ui / name).stat().st_size > 0
