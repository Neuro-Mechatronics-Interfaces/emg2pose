from pathlib import Path

import pytest


@pytest.fixture
def library(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setenv("POSE_STUDIO_HOME", str(tmp_path / "studio"))
    from anatomy_library import StudioLibrary

    return StudioLibrary


def test_library_reopens_without_source_and_deduplicates(library, tmp_path):
    initial = library()
    assert initial.snapshot() == dict(avatars=[], selected="default", port=5011, enabled=None)
    source = tmp_path / "résumé.glb"
    source.write_bytes(b"test avatar")
    entry = initial.store(str(source), source.read_bytes())
    initial.select(entry["id"])
    source.rename(tmp_path / "moved.glb")
    reopened = library()
    assert reopened.read(entry["id"]) == b"test avatar"
    assert reopened.store("renamed.glb", b"test avatar") == entry
    assert reopened.snapshot()["avatars"] == [dict(name="résumé.glb", id=entry["id"])]
    assert reopened.snapshot()["selected"] == entry["id"]
    other = reopened.store("résumé.glb", b"different avatar")
    reopened.select(other["id"])
    initial.remove(entry["id"])
    assert library().snapshot()["selected"] == other["id"]
    reopened.remove(other["id"])
    assert library().snapshot()["selected"] == "default"
    assert (tmp_path / "moved.glb").read_bytes() == b"test avatar"
    with pytest.raises(ValueError):
        reopened.select(entry["id"])
    with pytest.raises(ValueError):
        reopened.read("../../private")


def test_connection_and_selection_are_independent(library):
    lib = library()
    key = lib.store("a.vrm", b"test")["id"]
    lib.select(key)
    lib.save_connection(7254)
    assert library().snapshot()["enabled"] is True
    for invalid in (0, 65536, True, "5011"):
        with pytest.raises(ValueError):
            lib.save_connection(invalid)
    assert library().snapshot()["port"] == 7254
    lib.save_connection(None)
    assert library().snapshot()["enabled"] is False
    assert library().snapshot()["selected"] == key
    lib.select("default")
    saved = library().snapshot()
    assert saved["port"] == 7254 and saved["selected"] == "default"
    assert saved["avatars"][0]["id"] == key
    lib.save_connection(7255)
    assert library().snapshot()["enabled"] is True
    assert library().snapshot()["port"] == 7255
