#!/usr/bin/env bash
# Deploys the Python engine to Vercel as its own project (flight-log-engine).
#
# The extracted flight data is not in git, so this runs from a machine that has
# already run `python engine/fleet.py fetch` and started the engine once (which
# builds data/engine_cache.pkl). It bundles the engine code, the flight data and
# that prebuilt index, so the deployed engine starts in seconds.
#
#   bash scripts/deploy-engine.sh
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/.engine-deploy"
project="${ENGINE_PROJECT:-flight-log-engine}"

[ -f "$root/data/engine_cache.pkl" ] || { echo "Run the engine once first to build data/engine_cache.pkl"; exit 1; }

# Fresh copy every time, but keep .vercel (the project link).
mkdir -p "$out"
find "$out" -mindepth 1 -maxdepth 1 ! -name .vercel -exec rm -rf {} +
mkdir -p "$out/engine/results" "$out/data/flights"
cp "$root"/engine/*.py "$out/engine/"
cp "$root"/engine/results/benchmark.json "$out/engine/results/"
cp "$root"/data/flights/*.npz "$out/data/flights/"
cp "$root"/data/engine_cache.pkl "$out/data/"

# Vercel finds the FastAPI app through index.py at the project root.
cat > "$out/index.py" <<'EOF'
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))

from server import app  # noqa: E402,F401
EOF

# Same versions that built the cached index, so it loads instead of being rebuilt.
cat > "$out/requirements.txt" <<'EOF'
numpy==1.26.4
scipy==1.15.3
scikit-learn==1.7.2
pyulog==1.4.0
fastapi==0.141.1
EOF

# `vercel link` writes a short-lived token to .env.local; never upload it.
echo '.env*' > "$out/.vercelignore"

cd "$out"
npx -y vercel@latest link --yes --project "$project" >/dev/null
# Code + data + numpy/scipy/scikit-learn exceed the default 250 MB function size.
npx -y vercel@latest env ls production 2>/dev/null | grep -q VERCEL_SUPPORT_LARGE_FUNCTIONS ||
  printf '1' | npx -y vercel@latest env add VERCEL_SUPPORT_LARGE_FUNCTIONS production >/dev/null
npx -y vercel@latest deploy --prod --yes
