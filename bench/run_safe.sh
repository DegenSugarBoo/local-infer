#!/bin/bash
# Safe runner for anything that touches the GPU or loads the model.
#
#   bench/run_safe.sh [--need-gb N] [--timeout S] [--max-swap-mb M] [--layers L] -- <command...>
#
# - One run at a time: takes an atomic lock (mkdir) and refuses if another run holds it.
# - Refuses to start if available memory (free+inactive+speculative+purgeable) is below need-gb + 1.5 GB.
# - Watchdog (every 0.5 s): kills the run if system swap grows more than max-swap-mb, if macOS memory
#   pressure reaches critical, or if the timeout expires. Exit code 99 = killed by watchdog.
# - --layers L sets LOCAL_INFER_LAYERS=L (slice mode: only the first L layers load and run).
# - Prints peak RSS of the command's process tree at the end.
#
# Rough need-gb: full model ~9 (+0.07 per 1K of -c context); slice of 4 layers ~1.5; kernel bench ~1.
set -u

NEED_GB=9
TIMEOUT=900
MAX_SWAP_MB=256
LAYERS=""
SKIP_PRECHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --need-gb) NEED_GB="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --max-swap-mb) MAX_SWAP_MB="$2"; shift 2 ;;
    --layers) LAYERS="$2"; shift 2 ;;
    --skip-mem-precheck) SKIP_PRECHECK=1; shift ;;  # owner-approved only; watchdog still applies
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: $0 [--need-gb N] [--timeout S] [--max-swap-mb M] [--layers L] -- cmd..." >&2; exit 2; }

# Full-model runs (local-infer without --layers) need an explicit opt-in: ALLOW_FULL_MODEL=1.
case " $* " in
  *local-infer*)
    if [ -z "$LAYERS" ] && [ "${ALLOW_FULL_MODEL:-0}" != "1" ]; then
      echo "[run_safe] REFUSED: full-model run without --layers. Use --layers 4 (slice), or set ALLOW_FULL_MODEL=1 (owner only)." >&2
      exit 5
    fi
    if [ -n "$LAYERS" ] && [ "$LAYERS" -gt 8 ]; then
      echo "[run_safe] REFUSED: --layers $LAYERS > 8. Slices must stay small." >&2; exit 5
    fi ;;
esac

LOCK=/tmp/local-infer-gpu.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  holder=$(cat "$LOCK/pid" 2>/dev/null || echo "")
  if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then
    echo "[run_safe] removing stale lock from dead pid $holder" >&2
    rm -rf "$LOCK"; mkdir "$LOCK" || exit 3
  else
    echo "[run_safe] REFUSED: another GPU run holds the lock (pid ${holder:-?}). Run one thing at a time." >&2
    exit 3
  fi
fi
echo $$ > "$LOCK/pid"
cleanup() { rm -rf "$LOCK"; }
trap cleanup EXIT

page=$(sysctl -n hw.pagesize)
avail_mb() {
  vm_stat | awk -v pg="$page" '
    /Pages free/        {f=$3} /Pages inactive/ {i=$3}
    /Pages speculative/ {s=$3} /Pages purgeable/ {p=$3}
    END {gsub(/\./,"",f);gsub(/\./,"",i);gsub(/\./,"",s);gsub(/\./,"",p); printf "%d", (f+i+s+p)*pg/1048576}'
}
swap_mb() { sysctl -n vm.swapusage | awk '{v=$6; sub(/M/,"",v); printf "%d", v}'; }
pressure() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 1; }  # 1 normal, 2 warn, 4 critical
tree_rss_mb() {  # RSS of pid and its descendants
  local root=$1
  ps -axo pid=,ppid=,rss= | awk -v r="$root" '
    {pp[$1]=$2; rs[$1]=$3}
    END {t=0; for (p in pp) {q=p; while (q!="" && q!=0 && q!=1) {if (q==r) {t+=rs[p]; break} q=pp[q]}} printf "%d", t/1024}'
}

need_mb=$(awk -v g="$NEED_GB" 'BEGIN{printf "%d", (g+1.5)*1024}')
have_mb=$(avail_mb)
# Same threshold, but give the OS up to 60 s to settle (pages cached by the previous run are reclaimed
# into inactive/speculative within seconds) before refusing.
for _ in $(seq 1 12); do
  [ "$SKIP_PRECHECK" = 1 ] && break
  [ "$have_mb" -ge "$need_mb" ] && break
  sleep 5; have_mb=$(avail_mb)
done
if [ "$SKIP_PRECHECK" = 1 ]; then
  echo "[run_safe] WARNING: memory pre-check skipped (owner-approved); watchdog active" >&2
elif [ "$have_mb" -lt "$need_mb" ]; then
  echo "[run_safe] REFUSED: available ${have_mb} MB < needed ${need_mb} MB (need-gb ${NEED_GB} + 1.5 GB headroom). Close apps or use --layers." >&2
  exit 4
fi
if [ "$(pressure)" -ge 2 ]; then
  echo "[run_safe] REFUSED: memory pressure already elevated ($(pressure)). Wait for it to settle." >&2
  exit 4
fi

swap0=$(swap_mb)
echo "[run_safe] start: avail ${have_mb} MB, swap ${swap0} MB, timeout ${TIMEOUT}s, layers ${LAYERS:-all}" >&2
if [ -n "$LAYERS" ]; then export LOCAL_INFER_LAYERS="$LAYERS"; fi

"$@" 0<&0 &  # keep stdin (serve mode); bash gives background jobs /dev/null otherwise
child=$!
echo "$child" > "$LOCK/child"
start=$(date +%s)
peak=0
peak_wired=0
wired_mb() { vm_stat | awk -v pg="$page" '/wired down/{w=$4; gsub(/\./,"",w); printf "%d", w*pg/1048576}'; }
wired0=$(wired_mb)
reason=""
while kill -0 "$child" 2>/dev/null; do
  r=$(tree_rss_mb "$child"); [ "$r" -gt "$peak" ] && peak=$r
  wd=$(( $(wired_mb) - wired0 )); [ "$wd" -gt "$peak_wired" ] && peak_wired=$wd
  ds=$(( $(swap_mb) - swap0 ))
  if [ "$ds" -gt "$MAX_SWAP_MB" ]; then reason="swap grew ${ds} MB (limit ${MAX_SWAP_MB})"; fi
  if [ "$(pressure)" -ge 4 ]; then reason="memory pressure critical"; fi
  if [ $(( $(date +%s) - start )) -gt "$TIMEOUT" ]; then reason="timeout ${TIMEOUT}s"; fi
  if [ -n "$reason" ]; then
    echo "[run_safe] KILLING run: $reason" >&2
    pkill -TERM -P "$child" 2>/dev/null; kill -TERM "$child" 2>/dev/null
    sleep 2
    pkill -KILL -P "$child" 2>/dev/null; kill -KILL "$child" 2>/dev/null
    wait "$child" 2>/dev/null
    echo "[run_safe] end: killed after $(( $(date +%s) - start ))s, peak RSS ${peak} MB, peak extra wired ${peak_wired} MB, swap delta $(( $(swap_mb) - swap0 )) MB" >&2
    exit 99
  fi
  sleep 0.5
done
wait "$child"; rc=$?
echo "[run_safe] end: rc ${rc}, $(( $(date +%s) - start ))s, peak RSS ${peak} MB, peak extra wired ${peak_wired} MB, swap delta $(( $(swap_mb) - swap0 )) MB" >&2
exit $rc
