#!/usr/bin/env bash
# Catena completa per l'Ecuador: CoordGalaxy (rilevazione community) e poi la pipeline v2.
#
# I due stadi girano in ambienti conda diversi: CoordGalaxy ha bisogno di `uunet` che sta
# solo in `cb`, la pipeline v2 di transformers che sta in `toxiccoord`.
#
# Ogni passo logga a parte e NON interrompe la catena: se la rilevazione multiplex fallisce,
# quella a singolo layer potrebbe comunque essere disponibile al mattino.
set -u
cd "$(dirname "$0")" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
CG=$PWD; TC=$PWD/../ToxicCoord; LOGS=$TC/results/logs
mkdir -p "$LOGS"
ALG=glouvain_omega_0.1_gamma_1
declare -a NOMI ESITI TEMPI

step () {
  local nome="$1"; local env="$2"; shift 2
  local t0; t0=$(date +%s)
  echo "[$(date '+%H:%M:%S')] ==> $nome  (env: $env)"
  conda run -n "$env" --no-capture-output "$@" > "$LOGS/ec_${nome}.log" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  NOMI+=("$nome"); ESITI+=("$rc"); TEMPI+=("$dt")
  [ $rc -eq 0 ] && echo "[$(date '+%H:%M:%S')]     ok (${dt} min)" \
                || echo "[$(date '+%H:%M:%S')]     FALLITO rc=$rc (${dt} min) -> $LOGS/ec_${nome}.log"
  return 0
}

echo "avvio $(date '+%F %T')  |  1.470.529 post, 787 account coordinati, 21.138 di controllo"
echo

cd "$CG"
step coordgalaxy   cb  python3 main_ecuador.py
step add_label     cb  python3 scripts/add_label.py --dataset ecuador --algorithm "$ALG"
step build_tox     cb  python3 scripts/build_toxicity_dataset.py --dataset ecuador --algorithm "$ALG"

echo
echo "================ RIEPILOGO ================"
printf "%-14s %-12s %s\n" "passo" "esito" "minuti"
for i in "${!NOMI[@]}"; do
  [ "${ESITI[$i]}" -eq 0 ] && e=ok || e="FALLITO(${ESITI[$i]})"
  printf "%-14s %-12s %s\n" "${NOMI[$i]}" "$e" "${TEMPI[$i]}"
done
echo "fine $(date '+%F %T')"
echo
echo "Al mattino: se build_tox e' andato, il dataset per la pipeline v2 e' pronto."
echo "Restano da fare, con i numeri sotto gli occhi:"
echo "  - identity_attack sui post selezionati (Detoxify multilingual copre lo spagnolo)"
echo "  - pipeline v2 con lexicon_es.csv + dehatebert-mono-spanish"
echo "  - stadio 3: coordinati vs controllo, e finalmente il confronto fra community"
