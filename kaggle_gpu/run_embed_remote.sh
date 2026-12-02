#!/bin/zsh
# Embed one or more chunk files on a Kaggle GPU notebook and merge the vectors into data/index.
#   kaggle_gpu/run_embed_remote.sh STRATEGY [STRATEGY ...]      (after: scripts/embed_remote.py pack STRATEGY ...)
# Steps: 1 upload the bundle as a private dataset; 2 push kaggle_gpu/embed_gpu.py as a GPU script kernel; 3 wait; 4 download;
# 5 scripts/embed_remote.py merge for each strategy. The upload sends chunk text to Kaggle (where the competition data already lives).
set -e
cd "$(dirname "$0")/.."
[[ $# -ge 1 ]] || { echo "usage: run_embed_remote.sh STRATEGY [STRATEGY ...]"; exit 1; }
NAME="${(j:-:)@}"; B=data/index/remote/$NAME
[[ -f $B/dataset-metadata.json ]] || { echo "no bundle: run scripts/embed_remote.py pack $@ first"; exit 1; }
U=$(kaggle config view 2>/dev/null | awk -F': ' '/username/{print $2}' | tr -d ' ')
[[ -z "$U" ]] && { echo "kaggle username not configured"; exit 1; }
DS=wattbot-embed-${NAME//_/-}; KS=wattbot-embed-gpu-${NAME//_/-}
sed -i '' "s#USERNAME#$U#" $B/dataset-metadata.json
echo "== 1 dataset $U/$DS"
if kaggle datasets status "$U/$DS" >/dev/null 2>&1; then kaggle datasets version -p $B -m "repack $(date +%F)" --dir-mode skip
else kaggle datasets create -p $B --dir-mode skip; fi
for i in {1..30}; do st=$(kaggle datasets status "$U/$DS" 2>/dev/null | tail -1); echo "   $st"; [[ "$st" == *ready* ]] && break; sleep 20; done
[[ "$st" == *ready* ]] || { echo "dataset not ready"; exit 1; }
K=$B/kernel; mkdir -p $K; cp kaggle_gpu/embed_gpu.py $K/
cat > $K/kernel-metadata.json <<EOF
{"id": "$U/$KS", "title": "$KS", "code_file": "embed_gpu.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "dataset_sources": ["$U/$DS"], "competition_sources": [], "kernel_sources": []}
EOF
echo "== 2 kernel $U/$KS"; kaggle kernels push -p $K
echo "== 3 waiting"
while true; do
  st=$(kaggle kernels status "$U/$KS" 2>/dev/null | tail -1); echo "   $(date +%H:%M:%S) $st"
  case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) echo "kernel failed"; kaggle kernels output "$U/$KS" -p $K/out; tail -20 $K/out/*.log 2>/dev/null; exit 1;; esac
  sleep 60
done
echo "== 4 download"; kaggle kernels output "$U/$KS" -p $K/out; ls $K/out
echo "== 5 merge"; for s in "$@"; do .venv/bin/python scripts/embed_remote.py merge $s $K/out; done
