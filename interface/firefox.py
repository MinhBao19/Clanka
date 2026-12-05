"""Open the embedded controller in a compact Firefox panel on Linux."""

import ctypes as c
import fcntl
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from threading import Thread
from time import monotonic, sleep


WINDOW_WIDTH = 384
WINDOW_HEIGHT = 490
WINDOW_CLASS = "clanka-controller"
LOG = logging.getLogger(__name__)


def _set_panel_geometry(window):
    x11 = c.CDLL("libX11.so.6")
    x11.XOpenDisplay.argtypes = [c.c_char_p]
    x11.XOpenDisplay.restype = c.c_void_p
    x11.XCloseDisplay.argtypes = [c.c_void_p]
    x11.XInternAtom.argtypes = [c.c_void_p, c.c_char_p, c.c_int]
    x11.XInternAtom.restype = c.c_ulong
    x11.XChangeProperty.argtypes = [
        c.c_void_p, c.c_ulong, c.c_ulong, c.c_ulong, c.c_int, c.c_int,
        c.POINTER(c.c_ubyte), c.c_int,
    ]
    x11.XResizeWindow.argtypes = [c.c_void_p, c.c_ulong, c.c_uint, c.c_uint]
    display = x11.XOpenDisplay(None)
    if not display:
        raise OSError("Could not connect to the X11 display.")
    try:
        motif_hints = x11.XInternAtom(display, b"_MOTIF_WM_HINTS", 0)
        # MWM_HINTS_DECORATIONS with a decoration mask of zero.
        hints = (c.c_ulong * 5)(2, 0, 0, 0, 0)
        x11.XChangeProperty(display, window, motif_hints, motif_hints, 32, 0,
                            c.cast(hints, c.POINTER(c.c_ubyte)), len(hints))
        x11.XResizeWindow(display, window, WINDOW_WIDTH, WINDOW_HEIGHT)
    finally:
        x11.XCloseDisplay(display)


def _style_window(process):
    try:
        deadline = monotonic() + 12
        while process.poll() is None and monotonic() < deadline:
            clients = subprocess.check_output(["xprop", "-root", "_NET_CLIENT_LIST"], text=True, timeout=2)
            for window in re.findall(r"0x[0-9a-fA-F]+", clients):
                properties = subprocess.run(
                    ["xprop", "-id", window, "_NET_WM_PID", "_NET_WM_NAME"],
                    capture_output=True, text=True, timeout=2,
                ).stdout
                pid = re.search(r"^_NET_WM_PID\(CARDINAL\) = (\d+)$", properties, re.MULTILINE)
                if pid and int(pid[1]) == process.pid and "Clanka Controller" in properties:
                    _set_panel_geometry(int(window, 16))
                    return
            sleep(0.15)
        if process.poll() is None:
            LOG.warning("Could not find the Clanka Firefox window.")
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.warning("Could not size the Clanka Firefox window: %s", exc)
    finally:
        process.wait()


def _uses_profile(pid, profile):
    if not pid.isascii() or not pid.isdigit():
        return False
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        profile_arg = os.fsencode(profile)
        return any(option == b"--profile" and value == profile_arg for option, value in zip(args, args[1:]))
    except OSError:
        return False


def _prepare_profile(profile):
    chrome = profile / "chrome"
    chrome.mkdir(exist_ok=True)
    # These settings apply only to the dedicated controller profile.
    (profile / "user.js").write_text('''user_pref("toolkit.legacyUserProfileCustomizations.stylesheets", true);
user_pref("browser.aboutwelcome.enabled", false);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("termsofuse.bypassNotification", true);
''', encoding="utf-8")
    (chrome / "userChrome.css").write_text('''
#navigator-toolbox > *, #sidebar-main, #sidebar-box { display: none !important; }
#navigator-toolbox {
  display: grid !important;
  place-items: center;
  -moz-window-dragging: drag !important;
  height: 14px !important;
  min-height: 14px !important;
  padding: 0 !important;
  border: 0 !important;
  background: #11151b !important;
}
#navigator-toolbox::before {
  content: "";
  display: block;
  width: 32px;
  height: 3px;
  border-radius: 3px;
  background: #667485;
  pointer-events: none;
}
:root { min-width: 0 !important; min-height: 0 !important; }
''', encoding="utf-8")


def open_controller_window(port: int) -> subprocess.Popen | None:
    if not 1 <= port <= 65535:
        raise ValueError("A Firefox window needs a listening controller port.")
    if not os.getenv("DISPLAY") or not shutil.which("xprop"):
        raise OSError("The Firefox panel requires X11 or XWayland and xprop.")
    home = Path.home()
    local_browser = home / ".local" / "opt" / "clanka-firefox" / "firefox"
    firefox = os.getenv("CLANKA_FIREFOX")
    if not firefox:
        firefox = str(local_browser) if os.access(local_browser, os.X_OK) else shutil.which("firefox")
    if not firefox:
        raise FileNotFoundError("Firefox is required to open the controller window.")

    snap = home / "snap" / "firefox" / "common"
    data_home = home / ".local" / "share"
    if snap.is_dir() and Path(firefox) in (Path("/usr/bin/firefox"), Path("/snap/bin/firefox")):
        data_home = snap
    profile = (data_home / "clanka" / "controller" / f"firefox-{port}").resolve()
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (profile / ".clanka-window").open("a+", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        if _uses_profile(lock.read().strip(), profile):
            return None
        try:
            firefox_pid = (profile / "lock").readlink().name.rsplit("+", 1)[-1]
        except OSError:
            firefox_pid = ""
        if _uses_profile(firefox_pid, profile):
            return None

        _prepare_profile(profile)
        env = {**os.environ, "GDK_BACKEND": "x11", "MOZ_ENABLE_WAYLAND": "0"}
        process = subprocess.Popen([
            firefox, "--no-remote", "--profile", str(profile), "--class", WINDOW_CLASS,
            "--width", str(WINDOW_WIDTH), "--height", str(WINDOW_HEIGHT),
            "--new-window", f"http://127.0.0.1:{port}/window",
        ], stdin=subprocess.DEVNULL, env=env)
        lock.seek(0)
        lock.truncate()
        lock.write(f"{process.pid}\n")
    Thread(target=_style_window, args=(process,), name="clanka-firefox-window", daemon=True).start()
    return process
