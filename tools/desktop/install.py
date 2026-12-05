"""Install user-local application launchers for the controller and Rerun."""

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def quote_exec(arg):
    # Desktop Exec values have a separate quoting layer from desktop file strings.
    escaped = str(arg).replace("%", "%%").translate({ord(char): "\\" + char for char in '\\"$`'})
    return '"' + escaped.replace("\\", "\\\\") + '"'


def entry(name, comment, command, icon, startup_class):
    icon_path = str(icon).replace("\\", "\\\\")
    return "\n".join((
        "[Desktop Entry]",
        "Type=Application",
        f"Name={name}",
        f"Comment={comment}",
        "Exec=" + " ".join(quote_exec(arg) for arg in command),
        f"Icon={icon_path}",
        f"StartupWMClass={startup_class}",
        "Terminal=false",
        "Categories=Science;",
        "",
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775, help="controller server port")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    applications = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    rerun_icon = ROOT / "rerun" / "crates" / "top" / "re_viewer" / "data" / "app_icon.png"
    entries = {
        "rerun.desktop": entry(
            "Rerun", "Open the shared Rerun viewer",
            [ROOT / "tools" / "rerun" / "view.sh", "--ensure"], rerun_icon, "rerun",
        ),
        "clanka-controller.desktop": entry(
            "Clanka Controller", "Open the Baxter simulation controls",
            [sys.executable, Path(__file__).with_name("open_controller.py").resolve(), "--port", args.port],
            Path(__file__).with_name("clanka-controller.png").resolve(), "clanka-controller",
        ),
    }
    for name, content in entries.items():
        path = applications / name
        path.write_text(content, encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
