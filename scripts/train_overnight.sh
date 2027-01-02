#!/usr/bin/env bash
# The fine-tuning runs, one after the other. Finished ones are skipped.
#   1. memory_frames:  8 past frames, up to 64 steps back (50,000 steps)
#   2. memory_actions: the same 8 frames and the last 64 actions (50,000 steps)
#   3. own_pictures:   memory_actions, trained on its own pictures (25,000 steps)
#   4. normal_more:    memory_actions with normal training, to compare with (25,000 steps)
#   5. compass:        normal_more with a compass strip in the picture (25,000 steps)
#
#   bash ~/neural-maze/scripts/train_overnight.sh           # train
#   bash ~/neural-maze/scripts/train_overnight.sh --check   # only show what it would do
#
# Safe to run again at any time: finished runs are skipped, the others continue from their
# last checkpoint (every 10 minutes, and after Ctrl+C). Log: outputs/train_overnight.log
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ~/venvs/maze/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1

RUNS=(memory_frames memory_actions own_pictures normal_more compass)
GPU_MB=1000       # more than this in use = another program (the desktop itself needs about 300)
GPU_PERCENT=30
SPARE_MB=1500     # Windows must keep this much after Ubuntu has taken all it may use

mkdir -p outputs
exec > >(tee -ai outputs/train_overnight.log) 2>&1   # -i: Ctrl+C must not stop the log before the save

stop() { echo "STOPPED: $1"; echo "Fix this, then run the same command again. Nothing is lost."; exit 1; }
trap 'echo "STOPPED with Ctrl+C. Run the same command to continue."; exit 130' INT

# Prints what is wrong with the machine, or nothing if there is room to train.
problem() {
    local used busy windows free ubuntu need
    # The average of 5 looks, one second apart, because the load jumps around.
    read -r used busy < <(for _ in 1 2 3 4 5; do
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep "${LOOK_SECONDS:-1}"
    done | tr -d ',' | awk '{m += $1; u += $2} END {if (NR) printf "%d %d\n", m / NR, u / NR}')
    [[ -n "${used:-}" ]] || { echo "cannot read the GPU with nvidia-smi"; return; }
    windows=$(powershell.exe -NoProfile -Command '
        "MEM {0} {1}" -f [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1KB),
            [int]((Get-Process vmmemWSL, vmmem -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum / 1MB)
        (Get-Counter "\GPU Process Memory(*)\Dedicated Usage" -ErrorAction SilentlyContinue).CounterSamples |
            Where-Object CookedValue -gt 400MB | ForEach-Object { if ($_.InstanceName -match "pid_(\d+)") {
                "GPU {0} {1}" -f (Get-Process -Id $matches[1]).Name, [int]($_.CookedValue / 1MB) } }' 2>/dev/null | tr -d '\r')
    if (( used > GPU_MB || busy > GPU_PERCENT )); then
        echo "another program is using the GPU ($used MB, $busy% busy):" \
             "$(awk '/^GPU/ {printf "%s (%s MB) ", $2, $3}' <<< "$windows")- close it first (Ollama: quit it from its icon near the clock)"
        return
    fi
    read -r free ubuntu < <(awk '/^MEM/ {print $2, $3}' <<< "$windows")
    [[ -n "${free:-}" ]] || { echo "cannot read the free Windows memory with powershell.exe"; return; }
    need=$(( $(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo) + SPARE_MB ))
    if (( free + ubuntu < need )); then
        echo "memory is low: Windows has $free MB free, and $(( need - ubuntu )) MB is needed - close Chrome, Brave and other big apps"
    fi
}

check_machine() {
    local wrong; wrong=$(problem)
    if [[ -n "$wrong" ]]; then  # look again: the last run may still be letting go of the GPU
        sleep "${RETRY_SECONDS:-20}"
        wrong=$(problem)
    fi
    [[ -z "$wrong" ]] || stop "$wrong"
}

setting() { awk -v key="$2:" '$1 == key {print $2}' "configs/$1.yaml"; }

saved_step() {  # prints the step of the last checkpoint, or 0 if the run has not begun
    [[ -f "checkpoints/$1/last.pt" ]] || { echo 0; return; }
    python -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)["step"])' \
        "checkpoints/$1/last.pt" 2>/dev/null
}

exec 9> outputs/train_overnight.lock
flock -n 9 || stop "this script is already running in another window"
! pgrep -f "[t]rain.py --config" > /dev/null || stop "another training is already running"

echo; echo "===== $(date '+%Y-%m-%d %H:%M') ====="
for name in "${RUNS[@]}"; do
    step=$(saved_step "$name") || stop "checkpoints/$name/last.pt cannot be read; it was left as it is"
    goal=$(setting "$name" steps)
    (( step )) && at="step $step of $goal" || at="not started yet, goal $goal"
    echo "$name: $at, a checkpoint every $(setting "$name" ckpt_minutes) minutes"
done
if [[ "${1:-}" == --check ]]; then
    wrong=$(problem)
    echo "${wrong:+NOT READY: $wrong}"; [[ -n "$wrong" ]] || echo "READY to train"
    exit 0
fi

for name in "${RUNS[@]}"; do
    step=$(saved_step "$name") || stop "checkpoints/$name/last.pt cannot be read; it was left as it is"
    if (( step >= $(setting "$name" steps) )); then
        echo "$name is already finished: skipped"
        continue
    fi
    check_machine
    resume=(); [[ -f "checkpoints/$name/last.pt" ]] && resume=(--resume)
    echo "----- $(date '+%H:%M') training $name -----"
    python train.py --config "configs/$name.yaml" "${resume[@]}" || stop "the training of $name ended with an error (see above)"
done
echo "===== $(date '+%Y-%m-%d %H:%M') ALL DONE ====="
