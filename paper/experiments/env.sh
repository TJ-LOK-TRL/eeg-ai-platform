# Source from the platform's root before running any script here:
#     source paper/experiments/env.sh
# in the Python environment that has the engine's requirements. The engine is the folder
# ENGINE points at; by default, eeg-ai-platform-engine next to this repository. Its .env (dataset paths) is
# read when present.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="${ENGINE:-$(cd "$HERE/../../.." && pwd)/eeg-ai-platform-engine}"
if [ -f "$ENGINE/.env" ]; then set -a; source "$ENGINE/.env"; set +a; fi
export PYTHONPATH="$ENGINE:$PYTHONPATH"
# The scripts' shared modules (e.g. inner_speech.trials), importable from any folder here.
export PYTHONPATH="$HERE:$PYTHONPATH"
