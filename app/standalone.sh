#!/bin/bash
# Local use only. Includes cached weights and a relocatable uv-managed Python.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="app/build/standalone"
mkdir -p "$dest"
stage=$(mktemp -d "$dest/stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Second Listen.app"
ditto "app/build/Second Listen.app" "$app"
root="$app/Contents/Resources/Runtime"
mkdir -p "$root/engine"
cp engine/{index.html,mlx_asr.py,server.py} "$root/engine/"
python_root=$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')
[[ -f "$python_root/lib/libpython3.12.dylib" ]] || { echo "Use uv-managed Python 3.12"; exit 1; }
ditto "$python_root" "$root/python"
uv export --locked --no-dev --no-emit-project -o "$stage/requirements.txt" >/dev/null
uv pip install --target "$root/python/lib/python3.12/site-packages" -r "$stage/requirements.txt"
.venv/bin/python - "$root" <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import sys, shutil
for name in ['cohere-transcribe-2.0-nano', 'cohere-transcribe-2.0']:
    folder = Path(snapshot_download('CohereLabs/' + name, local_files_only=True))
    for file in ['model.safetensors', 'config.json', 'tokenizer.json', 'alignment_tokenizer/tokenizer.json']:
        target = Path(sys.argv[1]) / 'engine/weights' / name / file
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(folder / file, target)
PY
"$root/python/bin/python3.12" -IB "$root/engine/server.py" --help >/dev/null
codesign --force --sign - "$app"
codesign --verify --strict "$app"
rm -rf "$dest/Second Listen.app"
mv "$app" "$dest/"
echo "Built $dest/Second Listen.app"
