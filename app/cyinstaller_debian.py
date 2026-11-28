"""Launch a system-installed Debian package with per-user data and runtime folders."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

APP = Path(__file__).resolve().parent
ROOT = APP.parent


def main():
    manifest = json.loads((APP / "CyTool.json").read_text(encoding="utf-8-sig"))
    identifier, version = manifest["id"], manifest["version"]
    if ROOT != Path("/opt") / identifier:
        raise ValueError("The Debian launcher expects the system-managed package directory.")
    launcher = APP.parent / (ROOT.joinpath("_cyinstall/cyinstaller.json").is_file() and
        json.loads(ROOT.joinpath("_cyinstall/cyinstaller.json").read_text(encoding="utf-8"))
        ["platforms"]["linux"]["main_executable"] or "")
    if not launcher.is_file() or launcher.parent != ROOT:
        raise RuntimeError("CyInstaller's Debian application manifest is missing or invalid.")

    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    workspace = data_home / "CyTools" / identifier
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = workspace / "runtime"
    runtime.mkdir(exist_ok=True)
    (workspace / "data").mkdir(exist_ok=True)
    layer = workspace / "versions" / version
    layer.parent.mkdir(exist_ok=True)
    with (workspace / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not layer.exists():
            staging = Path(tempfile.mkdtemp(prefix="prepare-", dir=layer.parent))
            try:
                shutil.copytree(APP, staging / "app")
                shutil.copy2(launcher, staging / launcher.name)
                (staging / "data").symlink_to(workspace / "data", target_is_directory=True)
                (staging / "runtime").mkdir()
                (staging / "runtime/python").symlink_to(ROOT / "runtime/python", target_is_directory=True)
                bootstrap = ROOT / "runtime/bootstrap.py"
                if bootstrap.is_file():
                    shutil.copy2(bootstrap, staging / "runtime/bootstrap.py")
                for folder in ("engines", "interpreters", "components", "sources", "downloads",
                               "download-cache", "cuda-12.4", "huggingface", "ComfyUI", "comfy-base",
                               "comfy-python", "comfy-state", "restoration-envs"):
                    shared = runtime / folder
                    shared.mkdir(exist_ok=True)
                    (staging / "runtime" / folder).symlink_to(shared, target_is_directory=True)
                for folder in ("uv", "natives"):
                    source = ROOT / "runtime" / folder
                    if source.is_dir():
                        (staging / "runtime" / folder).symlink_to(source, target_is_directory=True)
                staging.rename(layer)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    env = {**os.environ, "CYTOOLS_CYINSTALL_ROOT": str(ROOT)}
    env["CYTOOLS_DEBIAN_APP_ROOT"] = str(layer)
    executable = layer / launcher.name
    os.execve(executable, [str(executable), *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
