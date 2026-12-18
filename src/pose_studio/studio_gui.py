"""Launch the Pose Studio desktop window and its local MyoSim server."""

from html import escape
import os
from pathlib import Path
import sys
from threading import Event


def studio_scripts():
    source = Path(__file__).resolve().parents[2] / "scripts"
    if (source / "studio_server.py").is_file():
        return source
    return Path(sys.prefix) / "share/emg2hand/scripts"


def panel(message=""):
    detail = f"<p>{escape(message)}</p>" if message else ""
    return f"""<!doctype html><meta charset="utf-8"><style>
    body {{background:#1e1e1e;color:#e6eff7;font:18px Segoe UI,sans-serif;
          display:grid;place-content:center;min-height:90vh;margin:0}}
    main {{max-width:620px;padding:32px}} h1 {{color:#84beff;font-weight:500}}
    p {{overflow-wrap:anywhere;line-height:1.6}}</style>
    <main><h1>Pose Studio</h1>{detail}</main>"""


def load_server():
    # The server needs its bundled sibling scripts. Use a distinct module
    # name so an already imported pose_studio package never shadows it.
    scripts = str(studio_scripts())
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import studio_server
    return studio_server


def main():
    scripts = studio_scripts()
    fallback = Path.home() / ".codex/worktrees/standalone-3d-viewer/NML_Hand_Exo/viewer"
    if not (scripts.parents[1] / "NML_Hand_Exo/viewer/demo/export_myohand.py").is_file() and fallback.is_dir():
        os.environ.setdefault("EMG2POSE_EXO_VIEWER", str(fallback))
    server_module = load_server()

    args = sys.argv[1:]
    if "-h" in args or "--help" in args:
        return server_module.main(args)
    if not any(arg.split("=", 1)[0] in ("--stream", "--mavis") for arg in args):
        args = ["--stream", *args]
    import webview

    closed = Event()
    window = webview.create_window("Pose Studio", width=1280, height=850, min_size=(820, 600),
                                   background_color="#1e1e1e",
                                   html=panel())
    window.events.closed += closed.set

    def run(server):
        if closed.is_set():
            return
        window.load_url(f"http://127.0.0.1:{server.server_port}/")
        server.timeout = .2
        while not closed.is_set():
            server.handle_request()

    def start():
        try:
            server_module.main(args, ready=run)
        except (Exception, SystemExit) as error:
            message = str(error)
            if isinstance(error, OSError) and getattr(error, "winerror", None) == 10048:
                message = "Port in use. Close the other app using this port and restart."
            if not closed.is_set():
                window.load_html(panel(f"Could not start Pose Studio. {message}"))
                print(message, file=sys.stderr)

    webview.start(start, gui="edgechromium" if sys.platform == "win32" else None)


if __name__ == "__main__":
    main()
