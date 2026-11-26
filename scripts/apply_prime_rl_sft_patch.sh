#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
SUBMODULE_PATH="external/prime-rl"
PRIME_RL_DIR="$REPO_ROOT/$SUBMODULE_PATH"
PATCH_DIR="$REPO_ROOT/src/rl/prime_rl/patches"

PATCH_FILES=(
  "$PATCH_DIR/rl-lora-init-adapter-prime-rl.patch"
  "$PATCH_DIR/rl-lm-head-temperature-compat-prime-rl.patch"
  "$PATCH_DIR/rl-metrics-all-aggregation-prime-rl.patch"
  "$PATCH_DIR/rl-buffer-round-robin-sampling-prime-rl.patch"
  "$PATCH_DIR/rl-rollout-task-state-column-prime-rl.patch"
  "$PATCH_DIR/rl-local-inference-ready-prime-rl.patch"
  "$PATCH_DIR/rl-vllm-dp-coordinator-timeout-prime-rl.patch"
)

EXPECTED_URL="$(git -C "$REPO_ROOT" config -f .gitmodules --get submodule.prime-rl.url)"
EXPECTED_COMMIT="$(git -C "$REPO_ROOT" rev-parse ":$SUBMODULE_PATH")"

if [ -e "$PRIME_RL_DIR/.git" ] && [ "$(git -C "$PRIME_RL_DIR" remote get-url origin)" != "$EXPECTED_URL" ]; then
  echo "[ERROR] $SUBMODULE_PATH origin does not match .gitmodules ($EXPECTED_URL)" >&2
  exit 1
fi

echo "[INFO] Resetting $SUBMODULE_PATH to $EXPECTED_COMMIT"
git -C "$REPO_ROOT" submodule update --init --checkout --force -- "$SUBMODULE_PATH" >/dev/null
git -C "$PRIME_RL_DIR" clean -fd >/dev/null

for patch_file in "${PATCH_FILES[@]}"; do
  echo "[INFO] Applying $(basename "$patch_file")"
  git -C "$PRIME_RL_DIR" apply -- "$patch_file"
done

echo "[INFO] Applied ${#PATCH_FILES[@]} Prime-RL patches on $EXPECTED_COMMIT"
