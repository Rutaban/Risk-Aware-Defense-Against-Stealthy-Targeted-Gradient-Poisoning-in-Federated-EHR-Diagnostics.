#!/usr/bin/env bash
# Downloads the five tables used by the paper from the open access
# MIMIC-IV Clinical Database Demo v2.2 (PhysioNet, ODbL licence) into data/raw/hosp/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw/hosp
BASE="https://physionet.org/files/mimic-iv-demo/2.2/hosp"
for t in patients admissions diagnoses_icd labevents d_labitems; do
  echo "downloading $t"
  curl -fsSL "$BASE/$t.csv.gz" -o "raw/hosp/$t.csv.gz"
  gunzip -f "raw/hosp/$t.csv.gz"
done
echo "done: $(ls raw/hosp/*.csv | wc -l | tr -d ' ') files in data/raw/hosp"
