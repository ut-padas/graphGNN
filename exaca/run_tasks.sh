#!/bin/bash
# exaca/run_tasks.sh CAMPAIGN [SLOTS] [THREADS]
# Simulations of a make_runs.py campaign in SLOTS x THREADS pinned cores (default: 8 threads, all cores), in the
# order of tasks.txt, then extraction on all cores. Existing VTKs and pickles are skipped. Array task i of n takes
# every n-th run.
# env: EXACA (required), EXTRACT_ARGS (extract options; unset: no extraction), EXTRACT (default: python -m extract)
set -u
C=$(realpath "$1"); T=${3:-8}; NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)   # TACC sets OMP_NUM_THREADS=1
S=${2:-$(( NCPU / T ))}
export C EXTRACT=${EXTRACT:-python -m extract} EXTRACT_ARGS=${EXTRACT_ARGS:-}
[ -x "${EXACA:-}" ] || { echo "EXACA: not an executable"; exit 1; }
(( S >= 1 && S * T <= NCPU )) || { echo "$S slots x $T threads > $NCPU cores"; exit 1; }
W=$(mktemp -d); Q=$W/queue
i=${SLURM_ARRAY_TASK_ID:-0}; n=${SLURM_ARRAY_TASK_COUNT:-1}; i=$(( i - ${SLURM_ARRAY_TASK_MIN:-0} ))
awk -v i=$i -v n=$n 'NF && (NR - 1) % n == i' "$C/tasks.txt" | tee $W/runs > $Q
echo "$(wc -l < $Q) runs, $S slots x $T threads ($(hostname))"

pop() { flock 9; local r; r=$(head -n 1 $Q); [ -n "$r" ] && sed -i 1d $Q && echo "$r"; } 9> $Q.lock

simulate() {  # slot
    local cores=$(( $1 * T ))-$(( $1 * T + T - 1 )) r t
    while r=$(pop); do
        [ -s $C/$r/$r.vtk ] && continue
        t=$SECONDS
        (cd $C/$r && OMP_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close taskset -c $cores $EXACA input.json \
            > exaca.log 2>&1) && echo "$r simulated $((SECONDS - t)) s" || echo "$r FAILED exaca"
    done
}

extract() {   # name
    local d=$C/$1
    [ -s $d/$1.vtk ] && [ ! -s $d/$1.pkl ] || return 0
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $EXTRACT $d $d/$1.pkl.tmp $EXTRACT_ARGS > $d/extract.log 2>&1 \
        && mv $d/$1.pkl.tmp $d/$1.pkl || echo "$1 FAILED extract"
}
export -f extract

t=$SECONDS
for s in $(seq 0 $(( S - 1 ))); do simulate $s & done
wait
echo "simulations done in $((SECONDS - t)) s"
if [ -n "$EXTRACT_ARGS" ]; then
    t=$SECONDS
    xargs -P $NCPU -I{} bash -c 'extract {}' < $W/runs
    echo "extraction done in $((SECONDS - t)) s"
fi
echo "vtk $(ls $C/*/*.vtk 2>/dev/null | wc -l), pkl $(ls $C/*/*.pkl 2>/dev/null | wc -l)"
rm -rf $W
