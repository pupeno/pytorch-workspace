#!/usr/bin/env bash

# Fail fast, fail early, fail loud.
set -euo pipefail

workspace_dir="$PWD"

echo "==> Upgrading OS packages"
sudo apt-get update
sudo apt-get upgrade --yes

echo "==> Installing required packages and useful development tools"
sudo apt-get install --yes file python3-full ripgrep starship

echo "==> Installing uv"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "==> Installing PyTorch's build dependencies"
sudo apt-get install --yes build-essential cmake ninja-build python3 python3-pip python3-dev python3-venv libopenblas-dev

echo "==> Setting up PyTorch's Python venv"
cd "$workspace_dir/pytorch"
uv venv --allow-existing
source .venv/bin/activate
uv pip install -r requirements.txt

echo "==> Installing PyTorch's pinned Triton version"
bash scripts/install_triton_wheel.sh

echo "==> Setting up lintrunner"
make setup-lint

echo "==> Configuring the build environment"
for shell_rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
    grep -qxF 'export CUDA_HOME=/usr/local/cuda' "$shell_rc" || echo 'export CUDA_HOME=/usr/local/cuda' >> "$shell_rc"
    grep -qxF 'export PATH="$CUDA_HOME/bin:$PATH"' "$shell_rc" || echo 'export PATH="$CUDA_HOME/bin:$PATH"' >> "$shell_rc"
    grep -qxF 'export CMAKE_PREFIX_PATH=/usr/local' "$shell_rc" || echo 'export CMAKE_PREFIX_PATH=/usr/local' >> "$shell_rc"
    grep -qxF 'export LDFLAGS="-L/usr/local/cuda/lib64/ $LDFLAGS"' "$shell_rc" || echo 'export LDFLAGS="-L/usr/local/cuda/lib64/ $LDFLAGS"' >> "$shell_rc"
    # Cap parallel build jobs so PyTorch compiles don't exhaust RAM.
    grep -qxF 'export MAX_JOBS=8' "$shell_rc" || echo 'export MAX_JOBS=8' >> "$shell_rc"
    grep -qxF "source $workspace_dir/pytorch/.venv/bin/activate" "$shell_rc" || echo "source $workspace_dir/pytorch/.venv/bin/activate" >> "$shell_rc"
done
