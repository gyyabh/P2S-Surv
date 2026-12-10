<h1 align="center">P2S-Surv: Prototype-to-Structure Survival Prediction</h1>

<p align="center">
  <a href="supplementary/P2S-Surv_Supplementary.pdf"><img src="https://img.shields.io/badge/Supplementary-PDF-red" alt="Supplementary PDF"></a>
  <a href="."><img src="https://img.shields.io/badge/Code-PyTorch-green" alt="Code"></a>
</p>

P2S-Surv is a prototype and hypergraph learning framework for survival prediction from whole-slide images (WSIs). It aggregates patch-level representations into tissue prototypes, constructs semantic and spatial hypergraphs, and predicts discrete-time survival risk using a dual-stream hypergraph neural network (HGNN).

This repository provides the core implementation of P2S-Surv, including feature extraction, prototype clustering, hypergraph construction, model training, and multi-agent orchestration. Datasets, CONCH source code and checkpoints, and experiment outputs should be prepared separately.

## Environment Setup

Create and activate the Conda environment from the included `environment.yml`:

```powershell
conda env create -f environment.yml
conda activate P2S-Surv
```

If the environment already exists and needs to be recreated:

```powershell
conda env remove -n P2S-Surv
conda env create -f environment.yml
conda activate P2S-Surv
```

Verify the installation:

```powershell
python -c "import torch, numpy, pandas, sklearn, scipy, PIL, tqdm; print('P2S-Surv environment is ready'); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The environment file specifies the Conda and pip packages from the source environment, including CUDA 11.8 packages and PyTorch 2.1.1. CUDA availability depends on the target machine's NVIDIA driver and hardware.

Feature extraction also requires the CONCH implementation and its model checkpoint. Prepare these separately according to the CONCH distribution you use. The remaining stages consume generated feature or hypergraph pickle files and do not load the CONCH model.

## Project Structure

```text
P2S-Surv/
├── extract_features.py       # CONCH patch feature extraction
├── cluster_prototypes.py     # OT, K-means, and GMM prototype clustering
├── build_hypergraphs.py      # Semantic and spatial hypergraph construction
├── train.py                  # Model training, validation, and testing
├── orchestrator.py           # Multi-agent pipeline entry point
├── evaluation_agent.py       # Training metric evaluation and reporting
├── agent_base.py             # Agent base class and persistent message bus
├── agent_core.py             # LLM client, message types, and experiment memory
├── qa_agent.py               # Pipeline output quality checks
├── resource_scheduler.py     # GPU resource scheduling
├── config.example.json       # Multi-agent configuration template
├── environment.yml           # Conda environment specification
├── supplementary/            # Supplementary material PDF
└── utils/
    ├── models.py             # Dual-stream HGNN and survival prediction head
    ├── losses.py              # Discrete-time negative log-likelihood
    └── survival_metrics.py   # C-index, IBS, and time-dependent AUC
```

## Data Preparation

### Patch Images and Clinical Labels

Feature extraction reads a CSV with one row per WSI and a `wsi_name` column. Use a `patch_dir` column to specify each WSI's patch directory, or pass `--patch_root` and place each WSI's patches in a matching subdirectory. Patch filenames should include x and y coordinates as the first two underscore-separated fields, for example `1200_800.png`.

Training labels require `wsi_name`, `event`, and `time` columns. Use `event=1` for an observed event and `event=0` for a censored sample.

### Cross-Validation Splits

Each fold directory contains train, validation, and test CSV files. `global_bins.npy` stores the discrete time boundaries for that fold.

```text
data/splits/
├── fold_1/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── global_bins.npy
└── fold_2/
    └── ...
```

Each split CSV must include `wsi_name`, `event`, and `time`. Every WSI must have a matching `.pkl` file in the hypergraph directory.

### Intermediate File Formats

Feature pickle files contain `features` and `coords`. Prototype pickle files contain `prototypes` and `prototype_positions`. Hypergraph pickle files contain `prototypes`, `H_sem`, and `H_spa`.

```text
data/
├── features/
│   └── <wsi_name>.pkl
├── prototypes/
│   └── <configuration_name>/
│       └── <wsi_name>.pkl
└── hypergraphs/
    └── <wsi_name>.pkl
```

## End-to-End Workflow

Run feature extraction, prototype clustering, and hypergraph construction in order, then prepare the cross-validation splits and train the model.

### 1. Extract Patch Features

```bash
python extract_features.py \
  --data_csv ./data/all_data.csv \
  --patch_root ./data/patches \
  --checkpoint ./CONCH/checkpoints/pytorch_model.bin \
  --output_dir ./data/features \
  --device cuda
```

If the CSV contains valid paths in `patch_dir`, omit `--patch_root`. Use `--device cpu` if CUDA is unavailable.

### 2. Cluster Prototypes

```bash
python cluster_prototypes.py \
  --feature_dir ./data/features \
  --output_dir ./data/prototypes \
  --search_k 16 32 64 \
  --methods ot kmeans gmm
```

The script creates a subdirectory for each configuration and writes `search_report.json`. Use the directory listed in `best_config.config_dir` as the input to hypergraph construction.

### 3. Build Hypergraphs

```bash
python build_hypergraphs.py \
  --prototype_dir ./data/prototypes/<best_configuration> \
  --output_dir ./data/hypergraphs \
  --k_sem 5
```

Replace `<best_configuration>` with the directory selected from the clustering report.

### 4. Train the Model

```bash
python train.py \
  --splits_dir ./data/splits \
  --hypergraph_dir ./data/hypergraphs \
  --output_dir ./runs \
  --dataset_name TCGA \
  --n_folds 5 \
  --epochs 100
```

The trainer saves the best checkpoint for each fold according to validation C-index, then computes test C-index, IBS, and time-dependent AUC. Aggregate results are written to `run_*/summary.json`. Run `python train.py --help` to see all options.

## Multi-Agent Pipeline

Copy the example configuration and update its paths, training parameters, and stage settings:

```powershell
Copy-Item config.example.json config.json
python orchestrator.py --config .\config.json --work_dir .\runs\agent_work
```

Set `skip_stages` to skip completed stages. Supported values are `features`, `clustering`, and `hypergraph`; keep the list empty for a run that starts from patch images. Each run creates a separate `session_*` directory under the work directory. The `message_bus.json` file and agent logs contain pipeline messages, decisions, and errors.

If the spatial hypergraph fallback rate is too high, the hypergraph agent can request at most one re-clustering pass. Training self-check retries are controlled by `pretrain_max_retries`; coordinator-driven retraining is controlled by `max_retries`. Set either value to `0` to disable its corresponding retry behavior.

## Troubleshooting

| Issue | What to Check |
| --- | --- |
| WSI patches are not found | Check the CSV `patch_dir`, or confirm images exist under `--patch_root/<wsi_name>`. |
| Prototype files are missing during graph construction | Check `best_config.config_dir` in `search_report.json` and pass that directory to `--prototype_dir`. |
| Training reports missing hypergraphs | Confirm each split `wsi_name` has a matching pickle file in the hypergraph directory. |
| CUDA is unavailable | Check `torch.cuda.is_available()` and verify the installed NVIDIA driver and GPU. |
| The orchestrated pipeline stops | Inspect `message_bus.json` and the agent logs in the corresponding `session_*` directory. |

**Security:** Python pickle files can execute code during deserialization. Load only pickle files from trusted sources.
