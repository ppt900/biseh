# Repository Guidelines

## Project Structure & Module Organization

This repository implements BERT4NID, a Python research codebase for network intrusion detection. Core workflows are split by purpose: `vocab/` builds packet corpora and vocabulary, `preprocess/` prepares training datasets, `pre_training/` trains the language model, `fine_tuning/` handles supervised training, and `few_shot/` evaluates few-shot learning. Shared model and data utilities live in `uer/` and `utils/`; model settings are in `configs/`. `baselines/` contains independent comparison implementations, `images/` holds documentation figures, and `datasets/` is the expected location for generated data. Keep large datasets and checkpoints out of source changes unless explicitly required.

## Build, Test, and Development Commands

There is no root build system or unified test command. Install the dependencies listed in `README.md` and ensure CUDA, `tshark`, and required packet-processing tools are available for the relevant workflow. Typical entry points are:

- `python vocab/main.py` — create corpus and vocabulary (update its input paths first).
- `python preprocess/pretrain_dataset.py --corpus_path vocab/corpora.txt --vocab_path vocab/vocab.txt --dataset_path datasets/pretrained_bert_dataset.pt --processes_num 8 --target bert` — prepare pretraining data.
- `python pre_training/pretrain.py ...` — run pretraining with explicit dataset, vocabulary, and checkpoint paths.
- `python fine_tuning/finetune.py ...` or `python few_shot/few_shot.py ...` — run downstream experiments; see complete arguments in `README.md`.

Run scripts from the repository root so relative paths resolve consistently. Validate changes with a small, representative workflow and record the data/configuration used.

## Coding Style & Naming Conventions

Follow existing Python style: four spaces per indentation level, `snake_case` for modules, functions, and variables, and `PascalCase` for classes. Keep command-line options consistent with the existing `argparse` interfaces. Prefer focused changes within the relevant workflow and reuse helpers from `uer/` or `utils/` where appropriate. No root formatter or linter is configured.

## Testing Guidelines

No repository-wide test suite or coverage requirement is documented. For changes to preprocessing or training, run the affected script with a small fixture or sample input when feasible and check its output shape, labels, and paths. Baseline projects may have their own dependencies and tests; consult their local README before running them.

## Commit & Pull Request Guidelines

The top-level checkout does not expose usable Git history, so no commit-message convention can be confirmed. Use concise imperative commit subjects (for example, `Fix packet padding in preprocessing`). Pull requests should explain the experiment or behavior changed, list relevant data and configuration assumptions, include commands and results for validation, and link related issues. Include figures only when a user-visible or documented result changes.

## Data and Configuration

Do not commit private traffic captures, generated corpora, trained weights, or machine-specific absolute paths. Keep paths and experiment parameters explicit in commands or configuration, and scrub sensitive packet contents and credentials from logs or artifacts before sharing them.
