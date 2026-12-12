# Risk Aware Defense Against Stealthy Targeted Gradient Poisoning in Federated EHR Diagnostics

Code, results, paper and slides for the TEHI 2026 paper (Paper ID 35) by
Rutaban Jania, Joya Biswas, Farhan Sadik Ahmed and MD Fahim Hossain.

| | |
|---|---|
| Paper | [`paper/TEHI2026_Paper35_RiskAwareFL.pdf`](paper/TEHI2026_Paper35_RiskAwareFL.pdf) (Word version alongside) |
| Slides | [`presentation/TEHI2026_Paper35_Presentation.pptx`](presentation/TEHI2026_Paper35_Presentation.pptx) (PDF and talk script alongside) |
| Data | MIMIC-IV Clinical Database Demo v2.2, open access on PhysioNet, not redistributed here |

## Overview

Six simulated hospitals train a small classifier that predicts an oncology diagnosis from nine laboratory
values in the first 24 hours of admission, plus age and sex (MIMIC-IV Demo, 234 admissions from 99 patients,
21.8% positive). Two hospitals are malicious. They poison their updates with targeted suppression
(positives relabeled negative) or label inversion, and scale each update to stay inside a stealth budget *z*
computed from the distances the server publishes.

The Risk Aware Defense (RAD) scores every update with three signals,

* **G**, geometric evidence relative to the round's geometric median,
* **C**, a Clinical Impact Score measured on a small server validation split,
* **H**, the client's own risk history over the last five rounds,

puts each on a median and MAD scale, fuses them as R = αG + βC + γH, maps R to graded aggregation weights
(normal 1, down weight 0.3, quarantine 0, reject 0) with thresholds calibrated on attack free runs, aggregates
with a weighted geometric median, and writes every decision to a SHA-256 hash chain.

![Framework](results/fig1_framework.png)

## Main results

All values are means over 20 evaluation seeds (42 to 61) with two of six hospitals malicious and z = 3,
taken directly from the JSON files in `results/`.

| Finding | Value | Source |
|---|---|---|
| FedAvg specificity, no attack / under label inversion | 0.861 / 0.509 | `main_comparison.json` (Table 2) |
| RAD G+H / RAD two sided C specificity under inversion | 0.855 / 0.861 | `main_comparison.json` (Table 2) |
| Multi Krum / geometric median specificity under inversion | 0.832 / 0.704 | `main_comparison.json` (Table 2) |
| Detection AUROC, RAD full with sensitivity C (suppression / inversion) | 0.822 / 0.449 | `detection_roc_pr.json` (Table 3) |
| Detection AUROC, RAD two sided C (suppression / inversion) | 0.496 / 0.916 | `detection_roc_pr.json` (Table 3) |
| Detection AUROC, RAD G+H (suppression / inversion) | 0.644 / 0.846 | `detection_roc_pr.json` (Table 3) |
| Best centralized test AUROC on the real cohort (random forest) | 0.569 | `cohort_diagnostics.json` (Sect. 5.1) |
| Synthetic cohort, suppression, FedAvg / RAD G+H sensitivity | 0.585 / 0.996 | `synthetic_check.json` (Table 5) |
| Audit chain, append time per round / growth per round | 16.8 µs / 1,919 bytes | `audit_security.json` (Sect. 5.6) |

On this small cohort no model, centralized or federated, separates the classes much better than chance,
so the real data results describe the trade off between sensitivity and specificity and how well attackers
are detected. Protection of a model that learns well is shown only on the synthetic cohort.

## Repository layout

```
data/           MIMIC-IV Demo loader (24 h window, patient level splits), synthetic generator, download script
federated/      model, hospital client, attacks, baseline aggregators and RAD, audit chain
experiments/    one script per table or figure; shared loop in common.py, statistics in stats_utils.py
results/        JSON outputs, figures, and the log of every run
paper/          final paper (PDF and DOCX), figure script, numbers.json with every number quoted in the paper
presentation/   conference slides (PPTX and PDF) and the talk script
```

| Script | Produces | Paper |
|---|---|---|
| `experiments/run_cohort_diagnostics.py` | `cohort_diagnostics.json` | Sect. 5.1, client behaviour in Sect. 5.4 |
| `experiments/run_main_comparison.py` | `main_comparison.json` | Table 2 |
| `experiments/run_sweeps.py` | `sweeps.json` | Fig. 2, attacker count and Dirichlet sweeps (Sect. 5.2) |
| `experiments/run_detection_metrics.py` | `detection_roc_pr.json` | Tables 3 and 4, Sect. 5.3 |
| `experiments/run_synthetic_check.py` | `synthetic_check.json` | Table 5 |
| `experiments/run_audit_security.py` | `audit_security.json` | Sect. 5.6 |
| `experiments/tune_risk_weights.py` | `risk_weight_search.json` | weight grid in Sect. 3.4 |
| `paper/make_figures.py` | `fig1_framework.png`, `fig2_sweep.png`, `figS1_roc.png` | Figs. 1 and 2, supplementary ROC curves |
| `paper/build_numbers.py` | `paper/numbers.json` | every number quoted in the text |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All results were produced on CPU with Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, pandas 2.3.3 and
scikit-learn 1.6.1 (macOS, Apple silicon).

## Data

The MIMIC-IV Clinical Database Demo v2.2 is open access on PhysioNet
(<https://physionet.org/content/mimic-iv-demo/2.2/>, Open Database License). Fetch the five tables the
paper uses with

```bash
bash data/download_mimic_demo.sh
```

or download `patients`, `admissions`, `diagnoses_icd`, `labevents` and `d_labitems` from the `hosp` folder
yourself, decompress them, and place the CSV files in `data/raw/hosp/`. Scripts that report real data
results stop with a message when the files are missing; they never fall back to synthetic data silently.
The synthetic check needs no download.

## Reproduce

```bash
cd experiments
python run_cohort_diagnostics.py
python run_main_comparison.py
python run_sweeps.py
python run_detection_metrics.py
python run_synthetic_check.py
python run_audit_security.py
python tune_risk_weights.py

cd ../paper
python make_figures.py
python build_numbers.py
```

Each script writes `results/<name>.json` together with the software versions and seeds it used.
Evaluation seeds are 42 to 61, threshold calibration seeds 1 to 5 (attack free, disjoint from evaluation)
and weight tuning seeds 101 to 105. Timing numbers in `audit_security.json` depend on the machine.

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the MIMIC-IV Demo and PhysioNet as listed in the paper.

## Licence

Code is released under the MIT licence (see [`LICENSE`](LICENSE)). The paper and slides are the authors'
work for TEHI 2026 and are included for reference. MIMIC-IV Demo data remain under their PhysioNet licence.
