"""Application update entry points backed by this copy's CyInstaller."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

APP = Path(__file__).resolve().parent
APP_ROOT = APP.parent
_DIALOG = None
_MESSAGE = ""


def engine(ui=False):
    root = APP_ROOT
    layer = os.environ.get("CYTOOLS_DEBIAN_APP_ROOT")
    if layer and Path(layer).resolve() == APP_ROOT:
        packaged_root = os.environ.get("CYTOOLS_CYINSTALL_ROOT")
        if packaged_root:
            root = Path(packaged_root).resolve()
    directory = root / "_cyinstall"
    receipt = directory / "app-install.json"
    if not receipt.is_file():
        raise FileNotFoundError("Install or extract this Tool from its CyInstaller release to enable updates.")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    expected = json.loads((APP / "CyTool.json").read_text(encoding="utf-8-sig"))["id"]
    if record.get("app_id") != expected:
        raise ValueError("CyInstaller registration belongs to a different Tool.")
    exe = "cyinstall-ui" if ui else "cyinstall"
    executable = directory / (exe + (".exe" if os.name == "nt" else ""))
    if not executable.is_file():
        raise FileNotFoundError("Repair this Tool with its original CyInstaller installer or portable archive.")
    return executable


def command(*args):
    executable = engine()
    result = subprocess.run([executable, "--json", *args], cwd=executable.parent, text=True,
                            encoding="utf-8", errors="replace", capture_output=True, timeout=900,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    final = None
    for line in result.stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("type") == "result":
            final = value
    if final is None:
        raise RuntimeError(result.stderr.strip() or f"CyInstaller exited with code {result.returncode}.")
    if result.returncode not in (0, 100, 102, 103):
        raise RuntimeError(final.get("message", final.get("error", "CyInstaller update failed.")))
    return final


def show():
    global _DIALOG
    if _DIALOG is not None and _DIALOG.poll() is None:
        return _DIALOG.pid
    executable = engine(ui=True)
    if sys.platform == "linux":
        from imgui_bundle import hello_imgui
        runner = hello_imgui.get_runner_params()
        if runner is not None:
            signal.signal(signal.SIGTERM, lambda *_: setattr(runner, "app_shall_exit", True))
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
    _DIALOG = subprocess.Popen([executable, "update", "ui", "--wait-pid", str(os.getpid()), "--relaunch"],
                               cwd=executable.parent, creationflags=flags,
                               start_new_session=os.name != "nt")
    return _DIALOG.pid


def draw(tr=None, enabled=True):
    global _MESSAGE
    from imgui_bundle import imgui

    if tr is None:
        try:
            from ui_common import tr
        except ImportError:
            tr = str
    imgui.begin_disabled(not enabled)
    if imgui.button(tr("Check for updates") + "##CyInstaller"):
        try:
            show()
            _MESSAGE = ""
        except (OSError, ValueError, RuntimeError) as error:
            _MESSAGE = str(error)
    imgui.end_disabled()
    if _MESSAGE:
        imgui.text_wrapped(_MESSAGE)


def application_check():
    local = json.loads((APP / "CyTool.json").read_text(encoding="utf-8-sig"))["version"]
    result = command("check")
    available = result.get("latest_version", result.get("available_version", result.get("latest", "")))
    changed = result.get("code") == 100
    return {**result, "installed": local, "current": local, "available": available,
            "version": available or local, "notes": result.get("message", ""), "stream": "application",
            "update_available": changed, "updateAvailable": changed, "newer": changed}


def take_relaunch_argument(argv):
    # The launcher passes this through on both platforms. Keep other app arguments intact.
    if "--cy-updated-from" not in argv:
        return None
    index = argv.index("--cy-updated-from")
    values = argv[index:index + 2]
    del argv[index:index + 2]
    if len(values) == 2:
        os.environ["CYTOOLS_UPDATED_FROM"] = values[1]
        return values[1]
    return None
