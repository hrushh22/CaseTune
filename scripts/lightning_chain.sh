#!/bin/bash
# Runs jobs from kaggle_job.py inside a Lightning AI Studio, one after another, for when the Studio cannot take
# commands from outside. Install it once from the Studio's own terminal:
#
#     bash /teamspace/uploads/casetune/lightning_chain.sh install
#
# It then runs at every Studio start (.lightning_studio/on_start.sh) and carries on where it stopped: training from
# its latest checkpoint, finished jobs skipped. A free Studio stops after 4 hours, so each run ends before then; the
# computer that starts the Studio again reads casetune/status and casetune/chain.log to know what happened.
#
# Inputs come from the teamspace Drive (uploads/casetune): jobs/<job>.py (kaggle_job.py's job files), inputs/data
# (the data job's output) and inputs/sft-2b/adapter. Outputs stay in this Studio, in casetune/<job>/work.
# jobs.txt on the Drive, if there, lists the jobs to run; a newer copy of this script on the Drive replaces the
# installed one at the next start, so changes need no new install.
set -u
SRC=/teamspace/uploads/casetune
STUDIO=/teamspace/studios/this_studio
HERE=$STUDIO/casetune
SESSION_HOURS=4
JOBS="grpo-2b serve-2b grpo-2b-noground"
[ -s "$SRC/jobs.txt" ] && JOBS=$(cat "$SRC/jobs.txt")

if [ "${1:-}" = install ]; then
    mkdir -p "$HERE" "$STUDIO/.lightning_studio"
    cp "$SRC/lightning_chain.sh" "$HERE/chain.sh"
    command -v python > "$HERE/python"  # this terminal's Python: the Studio's environment, with CUDA
    hook=$STUDIO/.lightning_studio/on_start.sh
    grep -qs "casetune/chain.sh" "$hook" || echo "nohup bash $HERE/chain.sh > /dev/null 2>&1 &" >> "$hook"
    nohup bash "$HERE/chain.sh" > /dev/null 2>&1 &
    echo "CaseTune chain started; it writes its progress to $HERE/chain.log"
    exit 0
fi

if [ -s "$SRC/lightning_chain.sh" ] && ! cmp -s "$SRC/lightning_chain.sh" "$HERE/chain.sh"; then
    cp "$SRC/lightning_chain.sh" "$HERE/chain.sh" && exec bash "$HERE/chain.sh"
fi
exec >> "$HERE/chain.log" 2>&1
start=$(( $(date +%s) - $(cut -d. -f1 /proc/uptime) ))  # the session began when this machine booted
PY=$(cat "$HERE/python")
log() { echo "$(date '+%a %b %d %H:%M') $*"; }
status() { echo "$*" > "$HERE/status"; }

if pgrep -f "$HERE/.*/job.py|python job.py" > /dev/null; then log "a job is already running"; exit 0; fi
if ! nvidia-smi > /dev/null 2>&1; then log "no GPU on this machine: nothing started"; status "no-gpu"; exit 0; fi
log "session started on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

for job in $JOBS; do
    dir=$HERE/$job
    grep -qs '"finished": true' "$dir/work/job-status.json" && continue
    mkdir -p "$dir/work" "$dir/input"
    [ -d "$dir/input/data" ] || cp -r "$SRC/inputs/data" "$dir/input/data"
    case $job in
        serve-*) adapter=$HERE/${job/serve/grpo}/work/adapter need=3.2 ;;  # serving measures the GRPO model
        clearcase-*) adapter=$HERE/${job/clearcase/grpo}/work/adapter need=1.0 ;;  # ClearCase with it, only
        *) adapter=$SRC/inputs/sft-2b/adapter need=1.0 ;;                  # GRPO starts from the SFT model
    esac
    rm -rf "$dir/input/model" && mkdir -p "$dir/input/model" && cp -r "$adapter" "$dir/input/model/adapter"
    cp "$SRC/jobs/$job.py" "$dir/job.py"
    # what is left of this session, less 15 minutes for start-up and saving
    hours=$("$PY" -c "print(round(($start + $SESSION_HOURS * 3600 - $(date +%s) - 900) / 3600, 2))")
    if ! "$PY" -c "import sys; sys.exit($hours < $need)"; then
        log "$job needs $need h, this session has $hours h left: waiting for the next one"
        status "waiting $job"
        exit 0
    fi
    log "$job started with $hours h"
    status "running $job"
    (cd "$dir" && CASETUNE_INPUT="$dir/input" CASETUNE_WORK="$dir/work" CASETUNE_HOURS=$hours \
        "$PY" job.py > "work/run-$(date +%Y%m%d-%H%M).log" 2>&1)
    code=$?
    if [ $code -ne 0 ]; then log "$job FAILED (exit $code)"; status "failed $job"; exit 0; fi
    if grep -qs '"finished": true' "$dir/work/job-status.json"; then log "$job done"; status "done $job"; continue; fi
    log "$job paused at its time limit"
    status "paused $job"
    exit 0
done
log "chain finished"
status "finished"
