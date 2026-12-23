#!/bin/sh
# Starts Breast Image Segmentation: sh start.sh   The first start also installs what it needs.
cd "$(dirname "$0")" || exit 1
if ! python3 -c "import sys; sys.exit(sys.version_info < (3, 10))" 2>/dev/null; then
  echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and try again."
  exit 1
fi
[ -x .venv/bin/python ] || python3 -m venv .venv || exit 1
if ! cmp -s requirements.txt .venv/installed.txt; then
  echo "Installing what the app needs. This happens once and takes a few minutes."
  .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt || exit 1
  cp requirements.txt .venv/installed.txt
fi
exec .venv/bin/python -m breastseg "$@"
