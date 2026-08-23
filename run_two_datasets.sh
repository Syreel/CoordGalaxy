#!/usr/bin/env bash
# Rilevazione delle community su due dataset nuovi, in fila. Solo CoordGalaxy: la parte che
# NON guarda il testo -- co-retweet, co-hashtag, co-URL, co-menzione, co-risposta -- e quindi
# e' indifferente alla lingua ed e' quella che satura la CPU. L'analisi del contenuto viene
# dopo, quando la macchina con GPU e' disponibile.
#
# Ordine: Venezuela1 (piu' piccolo e 93% inglese, quindi analizzabile subito con la pipeline
# gia' validata) prima di Cuba1 (5 milioni di post, 83% spagnolo). Se qualcosa non torna nel
# cablaggio lo si scopre dopo cento minuti invece che dopo sei ore.
#
# Ogni passo NON interrompe la catena: un fallimento su Venezuela1 non deve far perdere Cuba1,
# che e' indipendente.
#
# Uso:  nohup bash run_two_datasets.sh > ../ToxicCoord/results/logs/cg_two.log 2>&1 &
set -u
cd "$(dirname "$0")" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
LOGS=../ToxicCoord/results/logs
mkdir -p "$LOGS"
ALG=glouvain_omega_0.1_gamma_1
declare -a NOMI ESITI TEMPI

step () {
  local nome="$1"; shift
  local t0; t0=$(date +%s)
  echo "[$(date '+%H:%M:%S')] ==> $nome"
  conda run -n cb --no-capture-output "$@" > "$LOGS/cg_${nome}.log" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  NOMI+=("$nome"); ESITI+=("$rc"); TEMPI+=("$dt")
  [ $rc -eq 0 ] && echo "[$(date '+%H:%M:%S')]     ok (${dt} min)" \
                || echo "[$(date '+%H:%M:%S')]     FALLITO rc=$rc (${dt} min) -> $LOGS/cg_${nome}.log"
  return 0
}

echo "avvio $(date '+%F %T')"
echo "  venezuela1  1.246.290 post |   578 account coordinati (79.0%) | 93.2% en"
echo "  cuba1       5.000.000 post |   388 account coordinati (73.7%) | 83.0% es"
echo

for DS in venezuela1 cuba1; do
  step "${DS}_detect"  python3 "main_${DS}.py"
  step "${DS}_label"   python3 scripts/add_label.py --dataset "$DS" --algorithm "$ALG"
  step "${DS}_toxset"  python3 scripts/build_toxicity_dataset.py --dataset "$DS" --algorithm "$ALG"
done

echo
echo "================ RIEPILOGO ================"
printf "%-20s %-12s %s\n" "passo" "esito" "minuti"
for i in "${!NOMI[@]}"; do
  [ "${ESITI[$i]}" -eq 0 ] && e=ok || e="FALLITO(${ESITI[$i]})"
  printf "%-20s %-12s %s\n" "${NOMI[$i]}" "$e" "${TEMPI[$i]}"
done
echo "fine $(date '+%F %T')"
echo
echo "Al mattino, i tre numeri da guardare per ciascun dataset:"
echo "  1. quante community e come sono distribuite  (l'obiettivo: piu' di una grande)"
echo "  2. account di controllo che sopravvivono alla rete"
echo "  3. se le community coincidono con le lingue   (confonderebbe i confronti)"