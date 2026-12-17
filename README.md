# What Does Vocabulary-Free Fine-Grained Recognition Measure?

**An audit of reproducibility, name metrics and realistic discovery for FiNDR (CVPR 2026)**

Duc Nguyen Dong, Nhu Quynh Le, Van Chien Dang (supervisor: Dr. Thi Thuy Quynh Dao)

This repository contains the code, pre-registered protocols, results, experiment logs, paper draft and
competition documents of our audit of FiNDR, *Thinking Beyond Labels: Vocabulary-Free Fine-Grained
Recognition using Reasoning-Augmented LMMs* (Demidov et al., CVPR 2026, [arXiv:2512.18897](https://arxiv.org/abs/2512.18897)).

## Main findings

| Question | Finding |
|---|---|
| **RQ1. Does FiNDR reproduce with fresh LMM outputs?** | Clustering accuracy (cACC) reproduces within ±1.5 on Birds, Dogs, Cars and Flowers. Pets fails in 3/3 complete re-runs (80.40 ± 1.16 vs. 86.5) because the automatic metadata step answers "animal / species". The released Birds discovery images are CUB *test* images, and a double label shift in the shared Cars loader makes the published Cars sACC incorrect. |
| **RQ2. Does sACC measure naming?** | With reviewed synonym lists, the CLIP–FiNDR sACC gap on Flowers shrinks from 21.2 to 2.4 points and a hierarchical score finds no difference. On Cars the gap is real (5.7–6.6 points). |
| **RQ3. Realistic discovery?** | With long-tailed discovery sets in which 20% of classes are unseen, FiNDR loses 6–13 cACC. On 100 Vietnamese medicinal plant species the LMM names only 16% of images correctly (Pl@ntNet control: 31%). |
| **RQ4. Can a pre-registered fix help?** | Six fixes were frozen before their confirmation data were opened. v1–v3 fail; v4 (prototype refinement, anchor 0.5) fails on Cars/Dogs; v5 (anchor 0.7) passes on Aircraft/Food-101 (+3.25). Scoring all 49 cells with 8 methods and 2 CLIP backbones showed that the published transductive method TransCLIP beats v5 on 48/49 cells, so **v6** = FiNDR names + name merge + TransCLIP (no tuned constant) was frozen and **passed** on a second Viet Medi draw and DTD (+4.56/+3.94, +3.65/+6.17; mean +4.58; every seed positive). v6 gains on 48/49 cells; the one failure comes from the LLM merge (46 breeds grouped into "cat"/"dog"), and without the merge v6 gains on 49/49 cells with both backbones. Unconstrained transduction (k-means) is worse than FiNDR on 41/49 cells; a drift bound arcsin((1−a)/a) explains why anchoring/text regularisation is needed. |

Full v6 study tables: [`outputs/study/tables.md`](outputs/study/tables.md) (per cell, per method, cACC/sACC/NMI, L/14 ablation).

## Where each research question lives

| RQ | Code | Pre-registered protocol(s) | Results |
|---|---|---|---|
| RQ1 reproduction | `pilot_a/`, `scripts/send_vlm_openrouter.py`, `scripts/*repeat*` | — | `outputs/results/`, `outputs/imported/` |
| RQ2 name metrics | `pilot_b/` | — | `outputs/pilot_b/`, `outputs/review/` |
| RQ3 realistic discovery | `pilot_c/`, `scripts/vnmed_*.py`, `scripts/plantnet_*.py` | `configs/pilot_c_real_v1.json`, `configs/vnmed_v1.json`, `configs/plantnet_v1.json` | `outputs/pilot_c_real/`, `outputs/vnmed/`, `outputs/plantnet/` |
| RQ4 fixes v1–v5 | `scripts/pilot_c_v*.py`, `scripts/pilot_v4x.py` | `configs/pilot_c_metasel_v1.json` … `configs/pilot_c_v5.json`, `configs/pilot_v4x.json` | `outputs/pilot_c_*/`, `outputs/pilot_v4x/` |
| RQ4 v6 + 49-cell study | `scripts/study_cells.py` (cell registry, cache), `scripts/study_methods.py` (v4/v5 refinement, k-means, TransCLIP), `scripts/study_score.py`, `scripts/study_report.py`, `scripts/pilot_c_v6.py` | `configs/pilot_c_v6.json` | `outputs/pilot_c_v6/`, `outputs/study/` |

Paper draft: [`paper/main_final.pdf`](paper/main_final.pdf) (review version: [`paper/main.pdf`](paper/main.pdf)).
Round-2 progress report and slides: [`submission_round2/out/`](submission_round2/out/).

## Repository layout

```
.
├── pilot_a/              FiNDR re-implementation: classifier, metrics, LMM import, classifier-improvement searches
├── pilot_b/              synonym lists, multi-name and hierarchical re-scoring (CLIP, FineR, E-FineR, FiNDR)
├── pilot_c/              realistic (long-tail, missing-class) discovery
├── scripts/              entry points: data download/preparation, OpenRouter client, Pilot C fixes v1–v6, study_*.py
│   │                     (pilot_c_*.py, pilot_v4x.py), plant domain, repeated LMM runs, reports
│   └── exploratory/      one-off analyses used while developing fixes v2–v5
├── configs/              pre-registered protocols (each stores the SHA-256 of the code it froze)
├── tests/                unit tests (pytest)
├── experiments/local_vlm/  test with a local 9B LMM (Qwen3.5-9B via Ollama)
├── outputs/              all results written by the code
│   ├── manifests/        every discovery and test image used, per dataset and setting
│   ├── imported/         raw LMM responses and the names imported from them
│   ├── results/          Pilot A results (reproduction, re-runs)
│   ├── audit/ review/    name audits and reviewed synonym lists
│   ├── pilot_b/          Pilot B re-scoring
│   ├── pilot_c*/ pilot_v4x/  Pilot C settings and fixes v1–v6 (v4x = Cars/Dogs; v5 = Aircraft/Food-101; v6 = Viet Medi 2/DTD)
│   ├── study/            all 49 cells x 8 methods x 2 backbones (scores_B16.json, scores_L14.json, tables.md)
│   ├── improvement/      supervised classifier searches (outside the vocabulary-free protocol)
│   ├── vnmed/ plantnet/  Vietnamese medicinal plants and Pl@ntNet control
│   └── logs/             run logs, including API call counts
├── datasets/             derived species lists of the plant subsets (no images)
├── paper/                LaTeX source, figures (make_figures.py reads every number from outputs/), PDFs
├── submission_round2/    competition progress report, slides and evidence (sources + PDFs in out/)
└── docs/                 documentation (Vietnamese)
    ├── proposal_vi.md, project_summary_vi.md, setup_and_commands_vi.md, paper_outline_vi.md
    ├── lab_notebook_vi.md        dated log of every experiment, in chronological order
    ├── 1_reproduction/           Pilot A: analysis of paper vs. code, results, classifier improvements
    ├── 2_name_metrics/           Pilot B: building and reviewing the synonym lists
    ├── 3_realistic_discovery/    Pilot C: first real runs, metadata selection
    ├── 4_plants/                 choice of the plant datasets, Vietnamese medicinal plants, Pl@ntNet control
    └── 5_ai_checks/              AI-assisted name checks (no domain experts were available)
```

Some result files are byte-identical on purpose (for example two fix variants that produce the same names);
they are kept so that every protocol has its complete output.

## Not included

Images, datasets, model weights, CLIP features, saved classifiers (`*.pt`) and the upstream FiNDR code are not in the
repository because of size and licences. They are re-created by the scripts below. No API key is stored anywhere:
the OpenRouter client reads `OPENROUTER_API_KEY` from the environment.

## Reproducing

Windows, Python 3.12, one CUDA GPU (we used an RTX 5070 Ti, 16 GB).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install setuptools==78.1.0 wheel
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33

git clone https://github.com/demidovd98/FiNDR.git upstream/FiNDR
git -C upstream/FiNDR checkout 93ca20b70fdee7430d3ddada6544ce359b6ed8d3

.\.venv\Scripts\python.exe scripts/download_assets.py --only data     # checks MD5 of every file
.\.venv\Scripts\python.exe scripts/download_assets.py --only models
.\.venv\Scripts\python.exe -m pilot_a.prepare --dataset all
```

Then follow the commands in [`docs/setup_and_commands_vi.md`](docs/setup_and_commands_vi.md) and the lab notebook. Steps that call the LMM need
`$env:OPENROUTER_API_KEY`; total cost of all our runs was about US$5 (more than 8,200 calls).

## Data sources

CUB-200-2011, Oxford-IIIT Pets, Stanford Dogs, Stanford Cars, Flowers-102, FGVC-Aircraft, Food-101, DTD,
Pl@ntNet-300K and Viet Medi Species 2026
([paper](https://dl.acm.org/doi/10.1145/3774905.3795608), data DOI 10.34740/KAGGLE/DSV/19337728).
Please follow the licence of each dataset.

## Notes on the evaluation

* Synonym lists and name checks were made without domain experts: the Flowers review was drafted by an LLM and
  checked by one team member; the Cars list and the plant-name checks were made by an LLM with GBIF name resolution.
* TransCLIP (Zanella et al., NeurIPS 2024) is re-implemented in `scripts/study_methods.py` from the official code
  (github.com/MaxZanella/transduction-for-vlms, commit 6a9e8f3, AGPL-3.0); the original code is not redistributed.
* Only one LMM provider was available (Qwen2.5-VL-72B served with FP8 weights through OpenRouter).
* Supervised classifier improvements (`pilot_a/improve*.py`) use labelled validation images and are outside the
  vocabulary-free protocol; they are reported separately.
