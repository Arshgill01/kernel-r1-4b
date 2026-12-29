#!/usr/bin/env bash
# Host driver for launching Kernel-R1-4B live GPU GRPO training on Colab Ultra
# via the patched Public API colab CLI (~/.local/bin/colab).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
COLAB_CONFIG="${COLAB_CONFIG:-/tmp/kernel-r1-colab.json}"
SESSION="kernel-r1"
GPUS="H100,G4,A100,L4"
STEPS="60"
PILOT_1_STEP="15"
SAVE_EVERY="15"
SYNC_INTERVAL="90"
BASE_MODEL=""
RUN_EVAL="0"
EVAL_SAMPLES="4"
RUN_REPORT="0"
PUSH_HF="0"
DRY_RUN_HF="0"
HF_REPO="BrightyBrainiac/Kernel-R1-4B"
REUSE_SESSION="0"
KEEP_VM="0"
DRY_RUN="0"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash scripts/launch_colab_grpo.sh [OPTIONS] [-- EXTRA_RUNNER_ARGS...]

Provision (or reuse) a single named Colab Ultra GPU session, sync the repository,
run live GPU GRPO training with --timeout 0, periodically pull results/ logs,
download final results + checkpoints, and tear down the VM cleanly on exit.

Options:
  --gpus LIST          Comma-separated GPU fallback list (default: H100,G4,A100,L4)
  --steps N            Total GRPO training steps (default: 60)
  --session NAME       Named Colab session (default: kernel-r1)
  --config PATH        Isolated colab session state JSON (default: /tmp/kernel-r1-colab.json;
                       pass "" to use ~/.config/colab-cli/sessions.json)
  --base-model MODEL   Override base model (default: auto-selected by HardwareProfile)
  --pilot-1-step N     Step for Pilot-1 IFEval retention gate (default: 15)
  --save-every N       Checkpoint save interval in steps (default: 15)
  --sync-interval SEC  Seconds between live results downloads (default: 90, 0 disables)
  --eval               Run held-out 12-op GPU evaluation after training
  --eval-samples N     Samples per eval op (default: 4)
  --report             Generate HTML forensic report after run
  --push-hf            Run gated Hugging Face Hub adapter export after eval
  --dry-run-hf         Preview HF model card without pushing
  --hf-repo REPO       Target HF repo ID (default: BrightyBrainiac/Kernel-R1-4B)
  --reuse              Reuse existing active session instead of calling `colab new`
  --keep               Keep Colab VM alive after script exits (prints stop reminder)
  --dry-run            Print planned steps without allocating a VM
  -h, --help           Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --config) COLAB_CONFIG="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --pilot-1-step) PILOT_1_STEP="$2"; shift 2 ;;
    --save-every) SAVE_EVERY="$2"; shift 2 ;;
    --sync-interval) SYNC_INTERVAL="$2"; shift 2 ;;
    --eval) RUN_EVAL="1"; shift ;;
    --eval-samples) EVAL_SAMPLES="$2"; shift 2 ;;
    --report) RUN_REPORT="1"; shift ;;
    --push-hf) PUSH_HF="1"; shift ;;
    --dry-run-hf) DRY_RUN_HF="1"; shift ;;
    --hf-repo) HF_REPO="$2"; shift 2 ;;
    --reuse) REUSE_SESSION="1"; shift ;;
    --keep) KEEP_VM="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *)
      echo "[launch] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "$COLAB_BIN" ]]; then
  if command -v colab >/dev/null 2>&1; then
    COLAB_BIN="$(command -v colab)"
  elif [[ "$DRY_RUN" != "1" ]]; then
    echo "[launch] ERROR: colab CLI not found at $COLAB_BIN or PATH." >&2
    exit 1
  fi
fi

colab_cmd() {
  if [[ -n "$COLAB_CONFIG" ]]; then
    "$COLAB_BIN" --config "$COLAB_CONFIG" "$@"
  else
    "$COLAB_BIN" "$@"
  fi
}

SESSION_ACTIVE="0"
SYNC_PID=""
TMP_DIR=""

sync_live_results() {
  mkdir -p "$REPO_ROOT/results"
  local f
  for f in grpo_train.jsonl reward_hack_attempts.jsonl retention_canary.json retention_canary_history.json stage1_cold_start_summary.json grpo_train_summary.json eval_comparison.json kernel_r1_report.html; do
    colab_cmd download -s "$SESSION" \
      "/content/kernel-r1-4b/results/$f" \
      "$REPO_ROOT/results/$f" >/dev/null 2>&1 || true
  done
}

sync_final_artifacts() {
  echo "[launch] Packaging and downloading final results/ and checkpoints/ from VM..."
  local results_tar="$TMP_DIR/results.tar.gz"
  local ckpt_tar="$TMP_DIR/checkpoints.tar.gz"

  colab_cmd exec -s "$SESSION" --timeout 180 <<'PYEOF' || true
import tarfile
from pathlib import Path

root = Path("/content/kernel-r1-4b")
for sub, out_path in [("results", "/content/kr1_results.tar.gz"), ("checkpoints", "/content/kr1_checkpoints.tar.gz")]:
    src = root / sub
    if src.is_dir():
        with tarfile.open(out_path, "w:gz") as tf:
            tf.add(src, arcname=sub)
        print(f"[vm-sync] packed {src} -> {out_path}")
PYEOF

  if colab_cmd download -s "$SESSION" /content/kr1_results.tar.gz "$results_tar" >/dev/null 2>&1; then
    if [[ -s "$results_tar" ]]; then
      tar -xzf "$results_tar" -C "$REPO_ROOT"
      echo "[launch] Synced results/ -> $REPO_ROOT/results"
    fi
  else
    sync_live_results
  fi

  if colab_cmd download -s "$SESSION" /content/kr1_checkpoints.tar.gz "$ckpt_tar" >/dev/null 2>&1; then
    if [[ -s "$ckpt_tar" ]]; then
      tar -xzf "$ckpt_tar" -C "$REPO_ROOT"
      echo "[launch] Synced checkpoints/ -> $REPO_ROOT/checkpoints"
    fi
  fi
}

cleanup() {
  local exit_code=$?
  if [[ -n "$SYNC_PID" ]]; then
    kill "$SYNC_PID" 2>/dev/null || true
    wait "$SYNC_PID" 2>/dev/null || true
  fi
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi

  if [[ "$SESSION_ACTIVE" == "1" ]]; then
    if [[ "$KEEP_VM" == "1" ]]; then
      echo "" >&2
      echo "==================================================================" >&2
      echo "[launch] WARNING: Colab GPU session '$SESSION' left RUNNING (--keep)." >&2
      echo "[launch] Stop it when done so billable compute units do not leak:" >&2
      if [[ -n "$COLAB_CONFIG" ]]; then
        echo "  $COLAB_BIN --config $COLAB_CONFIG stop -s $SESSION" >&2
      else
        echo "  $COLAB_BIN stop -s $SESSION" >&2
      fi
      echo "==================================================================" >&2
    else
      echo "[launch] Stopping Colab session '$SESSION' to prevent VM leaks..." >&2
      colab_cmd stop -s "$SESSION" || echo "[launch] WARNING: failed to stop session '$SESSION' — run colab stop manually!" >&2
    fi
  fi
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

RUNNER_ARGS=(
  "--steps" "$STEPS"
  "--pilot-1-step" "$PILOT_1_STEP"
  "--save-every" "$SAVE_EVERY"
  "--hf-repo" "$HF_REPO"
)
if [[ -n "$BASE_MODEL" ]]; then
  RUNNER_ARGS+=("--base-model" "$BASE_MODEL")
fi
if [[ "$RUN_EVAL" == "1" ]]; then
  RUNNER_ARGS+=("--eval" "--eval-samples" "$EVAL_SAMPLES")
fi
if [[ "$RUN_REPORT" == "1" ]]; then
  RUNNER_ARGS+=("--report")
fi
if [[ "$PUSH_HF" == "1" ]]; then
  RUNNER_ARGS+=("--push-hf")
fi
if [[ "$DRY_RUN_HF" == "1" ]]; then
  RUNNER_ARGS+=("--dry-run-hf")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  RUNNER_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[launch] DRY RUN — no Colab VM will be provisioned."
  echo "  colab_bin:     $COLAB_BIN"
  echo "  colab_config:  ${COLAB_CONFIG:-<default>}"
  echo "  session:       $SESSION (reuse=$REUSE_SESSION, keep=$KEEP_VM)"
  echo "  gpus:          $GPUS"
  echo "  sync_interval: ${SYNC_INTERVAL}s"
  echo "  runner_args:   ${RUNNER_ARGS[*]}"
  exit 0
fi

TMP_DIR="$(mktemp -d /tmp/kr1-launch.XXXXXX)"

# 1. Provision or reuse ONE named Colab session (never churn GPUs in a loop).
if [[ "$REUSE_SESSION" == "1" ]]; then
  echo "[launch] Reusing existing Colab session '$SESSION'..."
  colab_cmd status -s "$SESSION"
  SESSION_ACTIVE="1"
else
  echo "[launch] Provisioning Colab session '$SESSION' with GPU priority: $GPUS"
  colab_cmd new -s "$SESSION" --gpu "$GPUS"
  SESSION_ACTIVE="1"
fi

# 2. Pack and upload repository snapshot (excluding local artifacts/git/caches).
SRC_TAR="$TMP_DIR/kernel-r1-src.tar.gz"
echo "[launch] Packing repository from $REPO_ROOT ..."
COPYFILE_DISABLE=1 tar -czf "$SRC_TAR" \
  -C "$REPO_ROOT" \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='checkpoints' \
  --exclude='results/*.jsonl' \
  --exclude='results/*.json' \
  --exclude='results/*.html' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  .

echo "[launch] Uploading source archive to /content/kernel-r1-src.tar.gz ..."
colab_cmd upload -s "$SESSION" "$SRC_TAR" /content/kernel-r1-src.tar.gz

echo "[launch] Unpacking repository at /content/kernel-r1-4b ..."
if ! colab_cmd ssh -s "$SESSION" -- \
  'mkdir -p /content/kernel-r1-4b && tar -xzf /content/kernel-r1-src.tar.gz -C /content/kernel-r1-4b' </dev/null 2>/dev/null; then
  colab_cmd exec -s "$SESSION" --timeout 120 <<'PYEOF'
import tarfile
from pathlib import Path

dest = Path("/content/kernel-r1-4b")
dest.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/kernel-r1-src.tar.gz", "r:gz") as tf:
    tf.extractall(dest)
print(f"[vm] Extracted repo into {dest}")
PYEOF
fi

# 3. Start periodic live results downloader (HTTP Contents API, non-blocking for kernel).
if [[ "$SYNC_INTERVAL" =~ ^[0-9]+$ ]] && [[ "$SYNC_INTERVAL" -gt 0 ]]; then
  (
    while true; do
      sleep "$SYNC_INTERVAL"
      sync_live_results
    done
  ) &
  SYNC_PID=$!
  echo "[launch] Started live results sync loop every ${SYNC_INTERVAL}s (pid=$SYNC_PID)."
fi

# 4. Generate remote bootstrap script with safely serialized argv and execute with --timeout 0.
REMOTE_BOOTSTRAP="$TMP_DIR/bootstrap.py"
python3 - "$REMOTE_BOOTSTRAP" "${RUNNER_ARGS[@]}" <<'PYEOF'
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
runner_args = sys.argv[2:]
script = f"""import subprocess, sys
cmd = [sys.executable, "-u", "/content/kernel-r1-4b/scripts/colab_train_runner.py", *{json.dumps(runner_args)}]
print("[vm-bootstrap] Executing:", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd,
    cwd="/content/kernel-r1-4b",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
sys.exit(rc)
"""
out_path.write_text(script, encoding="utf-8")
PYEOF

EXEC_ENV_ARGS=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  EXEC_ENV_ARGS+=("--env" "HF_TOKEN=$HF_TOKEN")
fi

echo "[launch] Starting live GPU GRPO training in session '$SESSION' (--timeout 0)..."
RUNNER_RC=0
colab_cmd exec -s "$SESSION" --timeout 0 \
  ${EXEC_ENV_ARGS[@]+"${EXEC_ENV_ARGS[@]}"} \
  -f "$REMOTE_BOOTSTRAP" || RUNNER_RC=$?

# Stop background poller before final archive download.
if [[ -n "$SYNC_PID" ]]; then
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  SYNC_PID=""
fi

# 5. Always download final results & checkpoints before exiting/stopping VM.
sync_final_artifacts

echo "[launch] Remote runner exited with status $RUNNER_RC."
exit "$RUNNER_RC"
