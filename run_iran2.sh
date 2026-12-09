#!/usr/bin/env bash
# Rilevazione delle community su iran2, piu' i due profili che dicono se il dataset e' usabile.
# Solo la parte CoordGalaxy: niente add_label ne' build_toxicity_dataset, che producono l'input
# di ToxicCoord e si possono lanciare in qualunque momento dopo -- leggono da disco quello che
# la rilevazione lascia.
set -u
cd "$(dirname "$0")" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
ALG=glouvain_omega_0.1_gamma_1
REPORT=logs/iran2_PROFILO.txt

echo "avvio $(date '+%F %T')"
echo "  iran2  1.631.793 post | 389 account IO (306 su en/es/ar), 6.615 di controllo"
echo

t0=$(date +%s)
conda run -n cb --no-capture-output python3 main_iran2.py > logs/iran2_detect.log 2>&1
rc=$?
echo "rilevazione: rc=$rc in $(( ($(date +%s)-t0)/60 )) min"

if [ $rc -ne 0 ]; then
  echo "FALLITA -- ultime righe:"; tail -20 logs/iran2_detect.log
  echo "nessun profilo prodotto" > "$REPORT"
  exit 1
fi

# Il criterio che conta ora e' community_by_language: community con post per lo piu' in
# en+es+ar, anche miste. community_profile resta per concentrazione e bilancio dei due lati.
{
  conda run -n cb --no-capture-output python3 scripts/community_by_language.py \
    --dataset iran2 --algorithm "$ALG"
  echo
  conda run -n cb --no-capture-output python3 scripts/community_profile.py \
    --dataset iran2 --algorithm "$ALG"
} > "$REPORT" 2>&1
echo "profilo -> $REPORT"
echo
cat "$REPORT"
echo
echo "fine $(date '+%F %T')"
