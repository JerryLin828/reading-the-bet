#!/usr/bin/env bash
# Copy the online experiment into the personal-site repo, where GitHub Pages
# serves it at https://jerrylin828.github.io/reading-the-bet/.
#
# The site is a Next.js static export: everything in public/ is copied as-is,
# so the experiment lives in public/reading-the-bet/. This script only copies
# files; review them, then commit and push in the site repo yourself.
#
# Usage: scripts/deploy_experiment.sh [path/to/JerryLin828.github.io]
set -euo pipefail

CODE="$(cd "$(dirname "$0")/.." && pwd)"
SITE="${1:-$HOME/Desktop/Work/CV/JerryLin828.github.io}"
DEST="$SITE/public/reading-the-bet"

[ -d "$SITE/.git" ] || { echo "not a git repo: $SITE" >&2; exit 1; }

"$CODE/.venv/bin/python" "$CODE/scripts/export_experiment.py"

mkdir -p "$DEST"
# --delete keeps the copy identical to experiment/; README.md stays in the project repo.
rsync -a --delete --exclude README.md --exclude .DS_Store "$CODE/experiment/" "$DEST/"

echo
echo "Copied experiment to $DEST"
grep -q 'datapipe_experiment_id: ""' "$DEST/config.js" \
  && echo "NOTE: no DataPipe ID in config.js, so the deployed study runs in pilot mode (data is downloaded)."
echo "Site repo status:"
git -C "$SITE" status --short
