#!/bin/zsh
# Score a packed rerank bundle on a Kaggle GPU notebook and merge the result into the local cache.
#   kaggle_gpu/run_remote.sh STRATEGY            (after: scripts/rerank_remote.py pack STRATEGY [PREV])
# Steps: 1 upload the bundle as a private Kaggle dataset; 2 push kaggle_gpu/rerank_gpu.py as a GPU script kernel that reads it;
# 3 wait for the kernel; 4 download scores.jsonl; 5 scripts/rerank_remote.py merge STRATEGY scores.jsonl.
# The upload sends corpus chunk text and the competition questions to Kaggle (where the competition data already lives).
# RACE=1 (default): the laptop reranker also runs, as a fallback; whichever finishes first is used (the laptop's partial file is
# set aside as rerank_STRATEGY.partial_local.jsonl when Kaggle wins). RACE=0: Kaggle only.
set -e
cd "$(dirname "$0")/.."
S=$1; [[ -z "$S" ]] && { echo "usage: run_remote.sh STRATEGY"; exit 1; }
B=data/retrieval/remote/$S; [[ -f $B/pairs.jsonl ]] || { echo "no bundle: run scripts/rerank_remote.py pack $S first"; exit 1; }
U=$(kaggle config view 2>/dev/null | awk -F': ' '/username/{print $2}' | tr -d ' ')
[[ -z "$U" ]] && { echo "kaggle username not configured"; exit 1; }
DS=wattbot-rerank-${S//_/-}; KS=wattbot-rerank-gpu-${S//_/-}
sed -i '' "s#USERNAME#$U#" $B/dataset-metadata.json
RACE=${RACE:-1}; LOCAL_PID=""
if [[ "$RACE" == "1" && ! -f data/retrieval/rerank_$S.jsonl ]]; then
  PREV=$(cat $B/prev.txt 2>/dev/null)
  nohup .venv/bin/python scripts/rerank_merge.py 100 $S $PREV > data/logs/rerank_${S}_local.log 2>&1 &
  LOCAL_PID=$!; echo "== 0 laptop reranker started as fallback (pid $LOCAL_PID, prev '$PREV')"
fi
echo "== 1 dataset $U/$DS ($(du -h $B/pairs.jsonl | cut -f1))"
if kaggle datasets status "$U/$DS" >/dev/null 2>&1; then kaggle datasets version -p $B -m "repack $(date +%F)" --dir-mode skip
else kaggle datasets create -p $B --dir-mode skip; fi
echo "   waiting for the dataset to be ready"
for i in {1..30}; do st=$(kaggle datasets status "$U/$DS" 2>/dev/null | tail -1); echo "   $st"; [[ "$st" == *ready* ]] && break; sleep 20; done
[[ "$st" == *ready* ]] || { echo "dataset not ready"; exit 1; }
K=$B/kernel; mkdir -p $K; cp kaggle_gpu/rerank_gpu.py $K/
cat > $K/kernel-metadata.json <<EOF
{"id": "$U/$KS", "title": "$KS", "code_file": "rerank_gpu.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "dataset_sources": ["$U/$DS"], "competition_sources": [], "kernel_sources": []}
EOF
echo "== 2 kernel $U/$KS"; kaggle kernels push -p $K
echo "== 3 waiting"
while true; do
  if [[ -n "$LOCAL_PID" ]] && ! kill -0 $LOCAL_PID 2>/dev/null && grep -q "^done in" data/logs/rerank_${S}_local.log 2>/dev/null; then
    echo "== laptop reranker finished first; cache data/retrieval/rerank_$S.jsonl is in place (Kaggle kernel left to finish on its own)"; exit 0
  fi
  st=$(kaggle kernels status "$U/$KS" 2>/dev/null | grep -o '"[A-Z_]*"' | head -1 | tr -d '"'); [[ -z "$st" ]] && st=$(kaggle kernels status "$U/$KS" 2>/dev/null | tail -1)
  echo "   $(date +%H:%M:%S) $st"
  case "$st" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo "kernel failed"; kaggle kernels output "$U/$KS" -p $K/out; cat $K/out/*.log 2>/dev/null | tail -20; exit 1;; esac
  sleep 60
done
echo "== 4 download"; kaggle kernels output "$U/$KS" -p $K/out; wc -l $K/out/scores.jsonl
if [[ -n "$LOCAL_PID" ]]; then
  kill $LOCAL_PID 2>/dev/null; sleep 2
  [[ -f data/retrieval/rerank_$S.jsonl ]] && mv data/retrieval/rerank_$S.jsonl data/retrieval/rerank_$S.partial_local.jsonl && echo "   laptop partial set aside"
fi
echo "== 5 merge"; .venv/bin/python scripts/rerank_remote.py merge $S $K/out/scores.jsonl
