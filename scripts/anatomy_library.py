"""Persistent local Pose Studio preferences and original rig files, outside Git."""

from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sqlite3


def library_path():
    project = Path(__file__).resolve().parents[1]
    if (project / "pyproject.toml").is_file():
        root = project.parent / "External_Resources" / "PoseStudio"
    else:
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "PoseStudio"
    return Path(os.environ.get("POSE_STUDIO_HOME", root)) / "library.sqlite3"


class StudioLibrary:
    def __init__(self, path=None):
        self.path = Path(path) if path else library_path()

    @contextmanager
    def database(self):
        # Short transactions with one connection per HTTP request. A crash
        # cannot leave the selected id pointing to a half-written model.
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS avatars "
                           "(id TEXT PRIMARY KEY, name TEXT NOT NULL, source BLOB NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS preferences "
                           "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise ValueError(f"Cannot access Pose Studio library at {self.path}: {exc}") from exc

    def snapshot(self):
        settings = {}
        avatars = []
        if self.path.exists():
            with self.database() as db:
                settings = dict(db.execute("SELECT key,value FROM preferences"))
                avatars = [dict(id=k, name=n) for k, n in db.execute("SELECT id,name FROM avatars ORDER BY rowid")]
        selected = settings.get("selected")
        port = int(settings.get("port", 5011))
        if not 1024 <= port <= 65535:
            raise ValueError("Saved UDP port is invalid.")
        return dict(avatars=avatars, selected=selected if any(a["id"] == selected for a in avatars) else "default",
                    port=port, enabled={"1": True, "0": False}.get(settings.get("enabled")))

    def save_connection(self, port, previous=None):
        last = port if port is not None else previous
        if last is not None and (type(last) is not int or not 1024 <= last <= 65535):
            raise ValueError("Invalid UDP port.")
        with self.database() as db:
            if last is not None:
                db.execute("INSERT OR REPLACE INTO preferences VALUES ('port',?)", (str(last),))
            db.execute("INSERT OR REPLACE INTO preferences VALUES ('enabled',?)", ("0" if port is None else "1",))

    def store(self, name, source):
        key = sha256(source).hexdigest()
        name = name.replace(chr(92), "/").split("/")[-1].strip()[:255] or "Avatar"
        with self.database() as db:
            db.execute("INSERT OR IGNORE INTO avatars VALUES (?,?,?)", (key, name, source))
            name, = db.execute("SELECT name FROM avatars WHERE id=?", (key,)).fetchone()
        return {"id": key, "name": name}

    def read(self, key):
        with self.database() as db:
            row = db.execute("SELECT source FROM avatars WHERE id=?", (key,)).fetchone()
        if not row or sha256(row[0]).hexdigest() != key:
            raise ValueError("Saved avatar unavailable. Import the original file again.")
        return row[0]

    def select(self, key):
        with self.database() as db:
            if key != "default" and not db.execute("SELECT 1 FROM avatars WHERE id=?", (key,)).fetchone():
                raise ValueError("Avatar was removed. Refresh the library.")
            db.execute("INSERT OR REPLACE INTO preferences VALUES ('selected',?)", (key,))

    def remove(self, key):
        with self.database() as db:
            db.execute("DELETE FROM avatars WHERE id=?", (key,))
            db.execute("DELETE FROM preferences WHERE key='selected' AND value=?", (key,))
