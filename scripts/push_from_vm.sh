#!/usr/bin/env bash
set -euo pipefail

# Build and push a Cog model from a cloud CPU VM (e.g. for patho-r1-7b ~16.6 GB).
# Usage:
#   export REPLICATE_API_TOKEN=r8_...          # or REPLICATE_CLI_AUTH_TOKEN=...
#   export HUGGING_FACE_HUB_TOKEN=hf_...
#   ./scripts/push_from_vm.sh patho-r1-7b

MODEL="${1:?Usage: $0 <model-dir-name>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${REPO_ROOT}/models/${MODEL}"

if [ ! -d "${MODEL_DIR}" ]; then
  echo "Unknown model directory: ${MODEL_DIR}" >&2
  exit 1
fi

if ! command -v cog >/dev/null 2>&1; then
  sudo curl -fsSL -o /usr/local/bin/cog https://github.com/replicate/cog/releases/latest/download/cog_Linux_x86_64
  sudo chmod +x /usr/local/bin/cog
fi

if [ -n "${REPLICATE_CLI_AUTH_TOKEN:-}" ]; then
  printf '%s' "${REPLICATE_CLI_AUTH_TOKEN}" | cog login --token-stdin
elif [ -n "${REPLICATE_API_TOKEN:-}" ]; then
  printf '%s' "${REPLICATE_API_TOKEN}" | docker login r8.im -u light770 --password-stdin
else
  echo "Set REPLICATE_CLI_AUTH_TOKEN or REPLICATE_API_TOKEN" >&2
  exit 1
fi

umask 077
printf '%s' "${HUGGING_FACE_HUB_TOKEN:-}" > /tmp/hf_token
trap 'rm -f /tmp/hf_token' EXIT

cd "${MODEL_DIR}"
cog push "r8.im/light770/${MODEL}" \
  --secret id=hf_token,src=/tmp/hf_token \
  --progress=plain
