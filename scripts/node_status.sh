#!/usr/bin/env bash
# List my running allocations (public MSI + lamche) with time left, CPUs, GPUs and live load.
# Usage: scripts/node_status.sh            -> table sorted by time left (longest first)
set -u
squeue --all -u "$USER" -h -t R -o "%i|%P|%j|%N|%L|%C|%b" | sort -u | while IFS='|' read -r id part name node left cpus gres; do
  load=$(timeout 15 ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$node" \
      "cut -d' ' -f1 /proc/loadavg; nproc --all; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';'" 2>/dev/null | tr '\n' ' ')
  # Convert D-HH:MM:SS / HH:MM:SS / MM:SS to minutes for sorting.
  mins=$(awk -v t="$left" 'BEGIN{d=0; if (index(t,"-")) {split(t,a,"-"); d=a[1]; t=a[2]}
         n=split(t,b,":"); if(n==3) m=b[1]*60+b[2]; else m=b[1]; print d*1440+m}')
  printf "%7s min | %-9s %-16s %-7s | job %s | cpus %s | %s | load/ncpu/gpu(util,mem): %s\n" \
    "$mins" "$left" "$part" "$node" "$id" "$cpus" "$gres" "${load:-unreachable}"
done | sort -rn
