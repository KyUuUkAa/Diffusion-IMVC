# Diffusion-Regularized Incomplete Multi-View Clustering with Reliability Guided Refinement


This repository contains the full-model training and evaluation script. It does not include the datasets, missing-view masks, or baseline implementations.


## Run an experiment


1. Create and activate a Python environment. Install dependencies with `python -m pip install -r requirements.txt`.
2. Place the dataset and its corresponding MATLAB mask file under `data/` using the paths configured in `train.py`. Each experiment expects ten missing-view masks. Exact reproduction requires the original masks.
3. For a single setting, set `TARGET_DATASET_NAMES = ['HW0.5']` in `train.py` for HandWritten at 50% missingness. By default all 15 settings run.
4. From the repository root, run `python train.py`. The script selects CUDA when available.


The default configuration uses 500 Stage I epochs, 100 Stage II epochs, and a batch size of 128. Each setting writes results to its own `AE_10fold_boundary_reliable_KL_*` directory, including CSV summaries, training traces, and Stage I checkpoints.
