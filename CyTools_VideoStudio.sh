#!/usr/bin/env sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$ROOT" = "/opt/cy.tool.videostudio" ]; then
    exec "$ROOT/runtime/python/bin/python" "$ROOT/app/cyinstaller_debian.py" "$@"
fi
exec "$ROOT/runtime/python/bin/python" "$ROOT/app/desktop.py" "$@"
