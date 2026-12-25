#!/usr/bin/env bash
# make_workspace.sh <task> <folder>: the repository as it was just before the task's fix,
# as a fresh git repository with one commit, so the fix is not in its history.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
fix="$(python3 -c "import json,sys; print(json.load(open('$here/tasks.json'))[sys.argv[1]]['fix'])" "$1")"
mkdir -p "$2"
git -C "$repo" archive "$fix^" | tar -x -C "$2"
cd "$2"
git init -q && git add -A && git -c user.name=trial -c user.email=trial@example.invalid commit -qm "Start"
