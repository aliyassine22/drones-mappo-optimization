#!/usr/bin/env bash
# Usage: NODE_DIR=<folder with node_modules/pptxgenjs and apply_theme.cjs> bash presentation/build.sh
set -e
cd "$(dirname "$0")/.."
NODE_PATH="$NODE_DIR/node_modules" APPLY_THEME="$NODE_DIR/apply_theme.cjs" node presentation/build_deck.cjs
python - <<'PY'
import zipfile
src = "presentation/drone_search_mappo.pptx"
z = zipfile.ZipFile(src); items = [(i.filename, z.read(i.filename)) for i in z.infolist() if not i.filename.endswith("/")]; z.close()
with zipfile.ZipFile(src, "w", zipfile.ZIP_DEFLATED) as o:
    for n, d in items: o.writestr(n, d)
PY
python presentation/build_html.py
