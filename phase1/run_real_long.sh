#!/usr/bin/env bash
# Long real-cluster runs: one full 200-interval episode (50 min) per controller, the
# episode length of the simulator, instead of the 15-20 interval windows of the
# sim-to-real and KEDA panels. Covers what a short window cannot: scale-in after the
# load drops and the policy holding its allocation for an hour.
#   CPU-bound    TANDEM, QR-DQN (in place), KEDA      Azure 1095 / Bitbrains 3800
#   memory-bound TANDEM, QR-DQN (recreate), KEDA+VPA  7600 (working set 320-480 MiB)
# Model seed 0, four workers, 180 max rps, fresh deployment before every run, as in
# run_real_reps.sh and run_real_mem_recreate.sh.
# Output: eval/real_long/<cell>__<controller>__<family>.csv (idempotent).
#   setsid nohup ./run_real_long.sh > logs/real_long.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
mkdir -p logs/real_long eval/real_long
export OMP_NUM_THREADS=1
PY="${PYTHON:-python3}"
DRV=(taskset -c 5)
STEPS=${STEPS:-200}
NS=hv-phase0
log() { echo "[$(date -u +%F' '%T)] $*"; }
declare -A WIN=( [azure:cpu]=1095 [bitbrains:cpu]=3800 [azure:mem]=7600 [bitbrains:mem]=7600 )
fam_args() { [ "$1" = bitbrains ] && echo "--trace-family bitbrains --cluster-tag bb" || echo ""; }
tag0() { [ "$1" = azure ] && echo all_azure || echo all; }
restore() {
  kubectl -n $NS set resources deploy/web-service -c web --requests=cpu=200m,memory=128Mi \
      --limits=cpu=500m,memory=256Mi >/dev/null 2>&1
}
restart_apps() {
  restore
  kubectl -n $NS rollout restart deploy/web-service >/dev/null
  kubectl -n $NS rollout status deploy/web-service --timeout=240s >/dev/null
  sleep 10
}
rl() {   # <cell> <family> <algo> <workload> <window key> [extra eval_real args]
  local cell=$1 fam=$2 algo=$3 wl=$4 key=$5; shift 5
  local out="eval/real_long/${cell}__${algo}__${fam}.csv" lg="logs/real_long/${cell}__${algo}__${fam}.log"
  [ -f "$out" ] && return 0
  restart_apps
  "${DRV[@]}" $PY -u eval_real.py --algo "$algo" --model-tag "$(tag0 $fam)" --seed 0 \
      --workload "$wl" --start "${WIN[$fam:$key]}" --steps "$STEPS" $(fam_args $fam) \
      --out "$out.tmp" "$@" > "$lg" 2>&1 && mv "$out.tmp" "$out"
  log "$cell $algo $fam rc=$? $(grep -o 'SLA [0-9.]*%' "$lg" | tail -1)"
}
keda() {   # <cell> <family> <keda|keda-vpa> <workload> <window key>
  local cell=$1 fam=$2 name=$3 wl=$4 key=$5
  local out="eval/real_long/${cell}__${name}__${fam}.csv" lg="logs/real_long/${cell}__${name}__${fam}.log"
  [ -f "$out" ] && return 0
  restart_apps
  kubectl apply -f keda/scaledobject-cpu.yaml >/dev/null
  for _ in $(seq 1 30); do
    kubectl get scaledobject web-service-keda -n $NS \
      -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null | grep -q True && break
    sleep 2
  done
  local vpa=(); [ "$name" = keda-vpa ] && vpa=(--vpa)
  "${DRV[@]}" $PY -u eval_real_keda.py --workload "$wl" --start "${WIN[$fam:$key]}" --steps "$STEPS" \
      --seed 0 "${vpa[@]}" $(fam_args $fam) --out "$out.tmp" > "$lg" 2>&1 && mv "$out.tmp" "$out"
  log "$cell $name $fam rc=$? $(grep -o 'SLA [0-9.]*%' "$lg" | tail -1)"
  kubectl delete -f keda/scaledobject-cpu.yaml --ignore-not-found >/dev/null
  sleep 5
}

kubectl get crd scaledobjects.keda.sh >/dev/null || { log "FATAL: KEDA CRDs missing"; exit 1; }
kubectl delete scaledobject web-service-keda -n $NS --ignore-not-found >/dev/null
trap 'restore; kubectl delete scaledobject web-service-keda -n '$NS' --ignore-not-found >/dev/null 2>&1' EXIT
kubectl uncordon k8s-worker3 k8s-worker4 >/dev/null
log "start: $STEPS intervals per run"
for fam in azure bitbrains; do
  rl   long_cpu-bound    $fam cvar-bellman-qrdqn cpu-bound    cpu
  rl   long_cpu-bound    $fam qrdqn              cpu-bound    cpu
  keda long_cpu-bound    $fam keda               cpu-bound    cpu
  rl   long_memory-bound $fam cvar-bellman-qrdqn memory-bound mem --mem-actuation recreate
  rl   long_memory-bound $fam qrdqn              memory-bound mem --mem-actuation recreate
  keda long_memory-bound $fam keda-vpa           memory-bound mem
done
log "ALL DONE"
touch eval/.real_long_done
