#!/usr/bin/env bash
# Rilevazione delle community su china2, piu' il profilo che dice se il dataset e' usabile.
# Solo la parte CoordGalaxy: niente add_label ne' build_toxicity_dataset, che servono a
# produrre l'input di ToxicCoord e si possono lanciare in qualunque momento successivo --
# leggono da disco quello che la rilevazione lascia, senza stato in memoria da preservare.
set -u
cd "$(dirname "$0")" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
ALG=glouvain_omega_0.1_gamma_1
REPORT=logs/china2_PROFILO.txt

echo "avvio $(date '+%F %T')"
echo "  china2  3.414.054 post | 191 account IO, 35.806 di controllo | 59,7% ar, 16,9% en (coord)"
echo

t0=$(date +%s)
conda run -n cb --no-capture-output python3 main_china2.py > logs/china2_detect.log 2>&1
rc=$?
echo "rilevazione: rc=$rc in $(( ($(date +%s)-t0)/60 )) min"

if [ $rc -ne 0 ]; then
  echo "FALLITA -- ultime righe:"; tail -20 logs/china2_detect.log
  echo "nessun profilo prodotto" > "$REPORT"
  exit 1
fi

# Il profilo e' il motivo per cui si e' lanciata la rilevazione: va prodotto subito, cosi'
# la risposta e' pronta senza dover ricostruire l'analisi.
conda run -n cb --no-capture-output python3 scripts/community_profile.py \
  --dataset china2 --algorithm "$ALG" > "$REPORT" 2>&1
echo "profilo -> $REPORT"
echo
cat "$REPORT"
echo
echo "fine $(date '+%F %T')"
