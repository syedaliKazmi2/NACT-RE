# NACT-RE: Auditing Requirements Benchmarks for Language-Model Contamination

This repository contains the code, data and results for the paper **"Have Language Models Seen the Requirements? A Naturalness-Adverse Contrast Test and Detector Validity Audit for the PROMISE NFR and PURE Benchmarks"**. The study searches five open pretraining corpora and GitHub for the benchmark statements and trains eleven deliberately contaminated control models (A–K). It evaluates seven item-level membership detectors and five dataset-level contamination tests on these controls and on 14 open models (Pythia, OLMo 2, Qwen2.5, SmolLM2, StarCoder2; up to 7B parameters). It also proposes **NACT**, the naturalness-adverse contrast test, which compares each statement with a rewording that two independent selector models find *more* natural. Everything runs on a CPU; no GPU and no paid API is needed.

<div align="center">
  <img src='./figures/framework.png' align="center" width=800>
  <p><em>Figure: Architecture of NACT (Figure 1 of the paper).</em></p>
</div>

<div align="center">
  <img src='./figures/study_design.png' align="center" width=800>
  <p><em>Figure: Study design (Figure 2 of the paper).</em></p>
</div>

<div align="center">
  <img src='./figures/code_structure.png' align="center" width=760>
  <p><em>Supplementary Figure: Repository code structure and data flow.</em></p>
</div>

---

## Repository Structure

```
NACT-RE/
├── preprocessing/
│   ├── build_items.py          # Extract PROMISE NFR (625) and PURE XML statements into data/items.csv
│   ├── make_twins.py           # Deterministic, label-preserving clean twins (synonym, modal and unit-quantity edits)
│   ├── patch_twins.py          # Re-score the twin side of items changed by the twin fix (first revision)
│   └── make_neighbours.py      # Mattern-style neighbours: 10 BERT single-word substitutions per statement
├── exposure/
│   ├── corpus_counts.py        # infini-gram exact counts in five open pretraining corpora (window w = 8/12/16)
│   └── github_copies2.py       # GitHub code-search copies for 100 PROMISE NFR + 100 PURE statements
├── controls/
│   ├── finetune_control.py     # Controls A, B: Pythia-410M on the seen half of the ARFF file (1 and 3 epochs)
│   ├── finetune_control2.py    # Controls C, D, E: other seed, canonical file order, Qwen2.5-0.5B base
│   └── finetune_control3.py    # Controls F–K: random labels, domain, text only, project split, mixed corpus
├── detectors/
│   ├── probe.py                # Loss, zlib, Min-K%, Min-K%++, suffix completion on originals and twins (HF models)
│   ├── probe_gguf.py           # The same for 4-bit GGUF models (llama.cpp), plus the ARFF label probe
│   ├── patch_gguf.py           # Twin-fix re-scoring for GGUF models
│   ├── score_texts.py          # Log-likelihood of neighbour texts (neighbourhood baseline)
│   ├── mink_k.py               # Min-K% / Min-K%++ sensitivity to k on the controls
│   ├── oren_test.py            # Exchangeability test (Oren et al.) on ordered ARFF shards
│   ├── label_probe_arff.py     # Label recall with the exact ARFF header, first-token scoring
│   └── label_probe_arff2.py    # Full-sequence label scoring (review-3 check)
├── nact/
│   ├── build_nact.py           # Step 1: naturalness-adverse twins, selected by GPT-2 and GPT-2 Medium
│   ├── nact_score.py           # Step 2: original vs adverse-twin log-probability (HF models)
│   └── nact_score_gguf.py      # Step 2 for 4-bit GGUF models
├── analysis/
│   ├── analyze.py              # RQ1 corpus exposure and first-round summaries
│   ├── analyze3.py             # Revision analyses: DeLong tests, calibrated twin test, labels, Oren, power
│   ├── analyze4.py             # Review-3 analyses: low-FPR metrics, clustered bootstrap, Holm/BH, NACT, quantisation
│   ├── pure_flow.py            # PURE extraction flow and near-duplicate analysis
│   ├── stats_util.py           # DeLong test helpers
│   ├── gen_tables.py           # LaTeX tables and number macros  -> paper_tables/
│   └── gen_tables3.py          # Review-3 tables and macros      -> paper_tables/
├── figures/
│   ├── figures.py  figures2.py  fig_nact_results.py   # Plots -> results/figs/ (created when you run them)
│   ├── framework.png  study_design.png  code_structure.png
│   └── tikz/                   # TikZ sources of the three diagrams (compile with pdflatex)
├── data/                       # Benchmarks, items, twins, NACT items, siblings, twin-validation ratings
├── results1/                   # Outputs, part 1 (89 files): arff_*, control_split*, corpus_counts*, github_*, mink_k_*,
│                               #   model_manifest, nact_*, neigh_*, oren_*, probe_* (first 8)
├── results 2/                  # Outputs, part 2 (60 files): remaining probe_*, r3_*, rev_*, rq*, sota_*, twin_*, retwin_*
├── paper_tables/               # Generated LaTeX tables and number macros (every number in the paper)
├── logs/                       # Run logs of the original experiments
├── legacy/                     # Superseded first-round scripts and the original batch drivers (for transparency)
├── download_models.py          # Download the Hugging Face models used
├── paths.py                    # Repository root and model cache location
├── NACT_decision_rule.md       # NACT decision rule, fixed before any model was scored
├── requirements.txt
└── README.md
```

---

## Environment Setup

**Requirements:** Python 3.10+ (tested with Python 3.13), PyTorch 2.3+, a 4-core CPU with 16 GB RAM. No GPU is needed.

```bash
# 1. Clone the repository
git clone https://github.com/syedaliKazmi2/NACT-RE.git
cd NACT-RE
# 2. Install dependencies
pip install -r requirements.txt
# 3. Download the models (cached in ./hf_cache; set HF_CACHE to use another folder)
python download_models.py EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-1b \
  EleutherAI/pythia-1.4b EleutherAI/pythia-2.8b gpt2 gpt2-medium gpt2-large bert-base-cased \
  allenai/OLMo-2-0425-1B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B HuggingFaceTB/SmolLM2-1.7B bigcode/starcoder2-3b
```

| Group | Model | Parameters | Run as |
|-------|-------|-----------|--------|
| Clean reference (Pile, no PROMISE NFR match) | EleutherAI/pythia-70m … pythia-2.8b | 70M–2.8B | HF, bfloat16 |
| NACT selectors (never audited) | gpt2, gpt2-medium | 124M, 355M | HF, float32 |
| Public training data | allenai/OLMo-2-0425-1B | 1B | HF, bfloat16 |
| Public training data | allenai/OLMo-2-1124-7B (`OLMo-2-7B-1124-Q4_K_M.gguf`) | 7B | GGUF Q4_K_M |
| Undisclosed data | Qwen/Qwen2.5-0.5B, 1.5B, 3B | 0.5B–3B | HF, bfloat16 |
| Undisclosed data | Qwen2.5-7B (`QuantFactory/Qwen2.5-7B-GGUF`, Q4_K_M) | 7B | GGUF Q4_K_M |
| Undisclosed data | HuggingFaceTB/SmolLM2-1.7B, bigcode/starcoder2-3b | 1.7B, 3B | HF, bfloat16 |

Exact model revisions and GGUF checksums are listed in `results/model_manifest.csv`. The two 7B GGUF files are expected in `/home/user/gguf/`, and the fine-tuned controls in `/home/user/ft/`, because the result files name the models by these paths. Create these folders, or symlinks to them, before you re-run the controls.

---

## Results Folders: Merge Before Running

The outputs are stored in two folders, `results1/` (89 files) and `results 2/` (60 files), because GitHub's web uploader accepts at most 100 files at a time. Together they make up the complete `results/` folder of the study (149 files). No file appears in both. Every script reads from and writes to `results/`, so **merge the two folders once after cloning**:

```bash
# Linux / macOS / Git Bash
mkdir -p results
cp -r results1/. results/
cp -r "results 2"/. results/
```

```powershell
# Windows PowerShell
New-Item -ItemType Directory -Force results | Out-Null
Copy-Item -Path "results1\*" -Destination results -Recurse
Copy-Item -Path "results 2\*" -Destination results -Recurse
```

The figure files in `results/figs/` are not stored. Re-create them from the merged results with `python figures/figures.py && python figures/figures2.py && python figures/fig_nact_results.py`. The three diagrams (`framework.png`, `study_design.png`, `code_structure.png`) are already in `figures/`.

---

## Data Preparation

PROMISE NFR is taken from the NoRBERT replication package (Zenodo 3837375) and PURE from Zenodo 1414117; both are already in `data/` under their original licences. The sibling requirement sets come from Dalpiaz et al. (RE'19) and PROMISE_exp (projects 16–49); see `data/siblings/LICENSE_RE2019.md`.

```bash
python preprocessing/build_items.py          # data/items.csv: 2,563 statements (622 PROMISE NFR, 1,941 PURE XML subset)
python preprocessing/make_twins.py           # data/items_sel.csv: 1,225 statements with their clean twins
python preprocessing/make_neighbours.py      # data/neighbours.csv: 10 BERT neighbours per PROMISE NFR statement
```

---

## Exposure Audit (RQ1)

```bash
# infini-gram exact counts: <threads> <comma-separated indices> <out.jsonl>; window size from WIN (8, 12 or 16)
WIN=12 python exposure/corpus_counts.py 8 v4_piletrain_llama,v4_dolma-v1_7_llama,v4_olmo-mix-1124_llama,v4_dclm-baseline_llama,v4_rpj_llama_s4 results/corpus_counts.jsonl
# GitHub code search (needs an authenticated `gh` CLI)
python exposure/github_copies2.py
```

---

## Positive Controls (Deliberate Contamination)

All controls continue the pretraining of the base model on benchmark text, as one would find it on GitHub:

| Parameter | Value |
|-----------|-------|
| Base model | Pythia-410M (control E: Qwen2.5-0.5B) |
| Optimiser | Adafactor, learning rate 5e-5, no relative step |
| Sequence | 8 ARFF lines per sequence, max 512 tokens, batch 1 |
| Epochs | 1 (control B: 3) |
| Seen / unseen split | random half of PROMISE NFR, seed 7 (`results/control_split*.csv`) |
| Torch seed | 0 |

```bash
python controls/finetune_control.py 1 4          # control A (1 epoch, 4 threads)
python controls/finetune_control.py 3 4          # control B (3 epochs)
python controls/finetune_control2.py 1 4 EleutherAI/pythia-410m 13 shuffled pythia410m-s13-ep1     # control C
python controls/finetune_control2.py 1 4 EleutherAI/pythia-410m 7 ordered  pythia410m-ordered-ep1  # control D
python controls/finetune_control2.py 1 4 Qwen/Qwen2.5-0.5B      7 shuffled qwen05b-s7-ep1          # control E
python controls/finetune_control3.py randlabel ctl-randlabel     # F: labels permuted among seen lines
python controls/finetune_control3.py domain    ctl-domain        # G: other requirements only (PROMISE_exp 16–49)
python controls/finetune_control3.py textonly  ctl-textonly      # H: statements as plain text, no labels
python controls/finetune_control3.py projsplit ctl-projsplit     # I: project-disjoint split
python controls/finetune_control3.py mix ctl-mix40k  40000       # J: mixed with 40k WikiText background tokens
python controls/finetune_control3.py mix ctl-mix150k 150000      # K: mixed with 150k background tokens
```

---

## Detectors and Dataset-Level Tests (RQ2, RQ4)

```bash
python detectors/probe.py EleutherAI/pythia-1b results/probe_EleutherAI_pythia-1b.csv 16          # item-level scores
python detectors/probe_gguf.py /home/user/gguf/Qwen2.5-7B.Q4_K_M.gguf Qwen/Qwen2.5-7B results/probe_gguf_Qwen2.5-7B.csv results/arff_gguf_Qwen2.5-7B.csv
python detectors/score_texts.py EleutherAI/pythia-1b data/neighbours.csv results/neigh_EleutherAI_pythia-1b.csv PROMISE_NFR
python detectors/oren_test.py EleutherAI/pythia-1b results/oren_EleutherAI_pythia-1b.csv 30         # exchangeability
python detectors/mink_k.py /home/user/ft/pythia-410m-promise-ep1 results/control_split.csv results/mink_k_ctrlA.csv
python detectors/label_probe_arff.py EleutherAI/pythia-1b results/arff_EleutherAI_pythia-1b.csv     # label recall
python detectors/label_probe_arff2.py HuggingFaceTB/SmolLM2-1.7B results/arff2_SmolLM2.csv 3        # full-sequence check
```

---

## NACT (RQ3)

```bash
python nact/build_nact.py                                                         # data/nact_items.csv
python nact/nact_score.py EleutherAI/pythia-1b results/nact_EleutherAI_pythia-1b.csv 4
python nact/nact_score_gguf.py /home/user/gguf/OLMo-2-7B-1124-Q4_K_M.gguf allenai/OLMo-2-1124-7B results/nact_gguf_OLMo-2-7B.csv
```

**Decision rule** (fixed before any model was scored, see `NACT_decision_rule.md`): flag a benchmark when the 95% project-clustered bootstrap lower bound of Δ = π(B) − π(S) is above zero **and** the Holm-adjusted one-sided p-value is below 0.05 (2,000 bootstrap resamples).

---

## Analysis, Tables and Figures

```bash
python analysis/analyze.py         # RQ1 summaries
python analysis/analyze3.py        # revision analyses        -> results/rev_*.csv
python analysis/analyze4.py        # review-3 analyses        -> results/r3_*.csv   (NBOOT=2000 by default)
python analysis/pure_flow.py       # PURE extraction flow and near duplicates
python analysis/gen_tables.py      # -> paper_tables/
python analysis/gen_tables3.py     # -> paper_tables/
python figures/figures.py && python figures/figures2.py && python figures/fig_nact_results.py   # -> results/figs/
```

After the merge, running `analyze3.py`, `analyze4.py`, `gen_tables.py` and `gen_tables3.py` on the stored results reproduces every summary file in `results/` and every file in `paper_tables/` byte for byte. We checked this on the final release.

**Hardware used in the experiments:**

| Experiment | Hardware | Time |
|------------|----------|------|
| Control training | 4-core CPU, 15 GB RAM, no GPU | 12–20 min per control (longer for the mixed-corpus controls) |
| NACT scoring | same | 3 min (410M) to 18 min (2.8B); about 25 min for a 7B GGUF model |
| Analyses and tables | same | about 7 min in total |

---

## Notes on the Data and Runs

**Twin revision.**
The first round of human ratings exposed a defect in the numeric rule of `preprocessing/make_twins.py`, which also rescaled list numbers, article references and calendar constants, and could push percentages above 100. The rule was fixed and 223 twins changed. `preprocessing/patch_twins.py` and `detectors/patch_gguf.py` recompute the twin side of every existing probe file for the changed items; all results in `results/` use the final twins. `retwin_changed_ids.csv` lists the affected items.

- `data/nact_items.csv` holds the benchmark and sibling statements with their adverse twins (`adv_twin`), the smallest selector gain (`adv_gain`) and whether the item was kept. `results/nact_candidates.csv` holds all 8,581 scored candidates.
- `data/siblings/` holds the Dalpiaz et al. (RE'19) sets (GPLv3, see `LICENSE_RE2019.md`) and `promise-reclass.csv`, the re-annotation used for the label canaries. `data/arff/PROMISE_exp.arff` is PROMISE_exp (Lima et al., 2019). `data/wikitext_bg.txt` holds the WikiText-103 background text of controls J and K (CC BY-SA).
- `data/twin_validation/` holds the two raters' judgements of 120 original–twin pairs (meaning and class ratings only).
- A 16-bit GGUF run of Pythia-1B was started and then stopped because of its CPU cost. The quantisation check therefore compares bfloat16 with 4-bit Q4_K_M only.
- `analyze3.py` skips the review-3 runs (controls F–K and the Pythia-1B GGUF check), which `analyze4.py` analyses. This keeps the first- and second-revision results unchanged.

---

## Citation

If you use this code or data, please cite the paper (details will be added after publication).

## License

Code: MIT (see `LICENSE`). PROMISE NFR, PURE and the sibling sets keep their original licences.
