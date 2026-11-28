"""GitHub ZIP staging and offline application rollback."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import psutil
from cytools_core.downloads import DownloadManager
from cytools_core.storage import RuntimeLock

from model_setup import unpack
from studio_settings import ROOT


def stage(url, digest, cancel, progress):
    raise RuntimeError('Use this copy’s CyInstaller update command.')


def activate(root, action):
    return None


def schedule(action):
    raise RuntimeError('Use this copy’s CyInstaller update command.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('apply', 'rollback'))
    parser.add_argument('root', type=Path)
    parser.add_argument('pid', type=int)
    parser.add_argument('created', type=float)
    args = parser.parse_args()
    try:
        process = psutil.Process(args.pid)
        if process.create_time() == args.created:
            process.wait(timeout=90)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        # Still running after 90 s: try anyway; locked files fail below with a clear error.
        pass
    deadline = time.monotonic() + 6
    while True:
        try:
            activate(args.root.resolve(), args.action)
            break
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.3)


if __name__ == '__main__':
    main()
