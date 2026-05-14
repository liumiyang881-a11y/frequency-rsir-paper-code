# Frequency-Domain Noise-Robust Remote Sensing Image Retrieval

This repository contains the core experimental code for a paper project on frequency-domain and noise-robust remote sensing image retrieval.

The repository is intentionally kept lightweight. It does not include remote sensing datasets, model checkpoints, extracted feature caches, generated reports, or large experiment outputs.

## Repository Structure

```text
.
+-- config.json
+-- docs/
|   +-- formal_experiment_protocol.md
|   +-- formal_experiment_status.md
|   +-- thesis_reference_notes.md
|   +-- three_month_paper_plan.md
+-- scripts/
|   +-- generate_formal_protocol.py
|   +-- run_formal_retrieval_baseline.py
|   +-- run_deep_clean_baseline.py
|   +-- run_clean_finetune_baseline.py
|   +-- build_formal_baseline_summary.py
+-- src/
    +-- freqrsir/
```

## Current Scope

The current code covers:

- formal train/query/gallery protocol generation;
- handcrafted spatial and frequency feature retrieval baselines;
- ImageNet-pretrained CNN fixed-feature retrieval baselines;
- clean supervised fine-tuning retrieval baselines;
- baseline summary report generation;
- helper modules for frequency features, spatial features, noise construction, and visualization.

## Data Policy

Datasets are not stored in this repository.

Expected local dataset layout:

```text
RESISC45_images/
+-- airplane/
|   +-- airplane_001.jpg
|   +-- ...
+-- airport/
+-- ...
```

Update paths in `config.json` or pass command-line arguments if the dataset is stored elsewhere.

## Basic Workflow

Generate the formal protocol:

```bash
python scripts/generate_formal_protocol.py
```

Run handcrafted spatial/frequency retrieval baselines:

```bash
python scripts/run_formal_retrieval_baseline.py
```

Run ImageNet-pretrained CNN fixed-feature baseline:

```bash
python scripts/run_deep_clean_baseline.py --model resnet50 --weights-version v2
```

Run clean supervised fine-tuning baseline:

```bash
python scripts/run_clean_finetune_baseline.py --model resnet18 --train-mode layer4 --epochs 1
```

Build the baseline summary:

```bash
python scripts/build_formal_baseline_summary.py
```

## Outputs

By default, scripts write generated files to `outputs/`. The `outputs/` directory is ignored by Git because it may contain large feature caches, checkpoints, reports, and intermediate results.

Small, final, paper-confirmed result tables can be added later after the experimental protocol is stable.
