#!/bin/bash
cd ~/Documents/Github/EnVE
S="vlm.backend=jetson vlm.follow=truth"
python3 -W ignore env_hil/run_case.py --scenario minimal_10 --sweep policy.name --reps 3 --set $S --out results/onboard_minimal.csv > results/onboard_minimal.log 2>&1
echo "minimal exit $?" >> results/onboard_status.txt
for p in office warehouse hospital; do
  python3 -W ignore env_hil/run_case.py --routes "${p}_00[0-2]" --sweep policy.name --set $S --out results/onboard_${p}.csv > results/onboard_${p}.log 2>&1
  echo "$p exit $?" >> results/onboard_status.txt
done
echo ALLDONE >> results/onboard_status.txt
