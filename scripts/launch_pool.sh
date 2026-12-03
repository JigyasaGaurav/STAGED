#!/usr/bin/env bash
# Work-stealing pool: one job per (config, seed), run detached on an allocated node.
#
#   scripts/launch_pool.sh <node> <n_parallel> <config> [<config> ...]
#
# - Configs are dispatched in the order given (pass the longest first: LPT). Seeds come
#   from each config's `seeds` list. A free slot takes the next job immediately (xargs -P).
# - Each config gets one run dir (created here with cfg.json); every seed writes its own
#   metrics_seed<S>.jsonl and run_seed<S>.log there. Rerunning the same line resumes:
#   pass RUN_DIRS="dir1 dir2 ..." (same order as configs) to reuse existing run dirs.
# - CPU work: BLAS threads per job = $THREADS (default 1); keep n_parallel x THREADS <= cores.
# - The pool log goes to ~/.cache/sparse_pool/ (orchestration chatter stays out of the repo).
set -euo pipefail
node=$1; npar=$2; shift 2
threads=${THREADS:-1}
repo=$(cd "$(dirname "$0")/.." && pwd)
py="$repo/.venv/bin/python"
logdir="$HOME/.cache/sparse_pool"; mkdir -p "$logdir"
stamp=$(date +%Y%m%d_%H%M%S)
jobs="$logdir/jobs_$stamp.txt"; : > "$jobs"

read -r -a reuse <<< "${RUN_DIRS:-}"
i=0
for cfg in "$@"; do
  if [ -n "${reuse[$i]:-}" ]; then run_dir=${reuse[$i]}; else
    run_dir=$(cd "$repo" && "$py" main.py --config "$cfg" --prepare-only); fi
  seeds=$(cd "$repo" && "$py" -c "from src.utils.config import load_config as l; print(*l('$cfg')['seeds'])")
  for s in $seeds; do echo "$cfg $s $run_dir" >> "$jobs"; done
  echo "$cfg -> $run_dir (seeds: $seeds)"
  i=$((i + 1))
done

runner='cfg=$1; s=$2; d=$3
export OMP_NUM_THREADS='"$threads"' OPENBLAS_NUM_THREADS='"$threads"' MKL_NUM_THREADS='"$threads"'
"'"$py"'" main.py --config "$cfg" seeds=[$s] output.run_dir="$d" output.shard=seed$s \
  > "$d/run_seed$s.log" 2>&1 && echo "ok   $cfg seed $s" || echo "FAIL $cfg seed $s (see $d/run_seed$s.log)"'

ssh -n -o BatchMode=yes "$node" "cd '$repo' && nohup bash -c '
  echo \"pool start \$(date) on \$(hostname), cpus: \$(nproc)\"
  xargs -P $npar -L 1 bash -c '\''$runner'\'' _ < \"$jobs\"
  echo \"pool done \$(date)\"' > '$logdir/pool_$stamp.log' 2>&1 < /dev/null &"
echo "launched $(wc -l < "$jobs") jobs on $node (x$npar, $threads threads each). pool log: $logdir/pool_$stamp.log"
