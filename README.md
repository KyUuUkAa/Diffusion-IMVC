# Diffusion-Regularized Incomplete Multi-View Clustering with Reliability Guided Refinement

This repository contains the full-model training and evaluation script. It does not include the datasets, missing-view masks, or baseline implementations.

## Run an experiment

1. Create and activate a Python environment. Install dependencies with `python -m pip install -r requirements.txt`.
2. Place the dataset and its corresponding MATLAB mask file under `data/` using the paths listed below. Each experiment expects ten missing-view masks. Exact reproduction requires the original masks.
3. For a single setting, set `TARGET_DATASET_NAMES = ['HW0.5']` in `train.py` for HandWritten at 50% missingness. By default all 15 settings run.
4. From the repository root, run `python train.py`. The script selects CUDA when available.

The default configuration uses 500 Stage I epochs, 100 Stage II epochs, and a batch size of 128. Each setting writes results to its own `AE_10fold_boundary_reliable_KL_*` directory, including CSV summaries, training traces, and Stage I checkpoints.

## Expected input paths

```text
data/CALTECH/Caltech101-7-multiview_missing0.5.mat
data/CALTECH/Caltech101-7.mat
data/CALTECH/cal--multiview_missing0.3.mat
data/CALTECH/cal1--multiview_missing0.1.mat
data/FASHION/Fashion.mat
data/FASHION/Fashion_percentDel_0.1.mat
data/FASHION/Fashion_percentDel_0.3.mat
data/FASHION/Fashion_percentDel_0.5.mat
data/HW/HW--multiview_missing0.3.mat
data/HW/HW--multiview_missing0.7.mat
data/HW/handwritten-5view.mat
data/HW/handwritten-5view_percentDel_0.5.mat
data/LAND/LAND--multiview_missing0.1.mat
data/LAND/LAND--multiview_missing0.3.mat
data/LAND/LandUse-21.mat
data/LAND/landuse--multiview_missing0.5.mat
data/Scene/SCENE15--multiview_missing0.5.mat
data/Scene/Scene--multiview_missing0.1.mat
data/Scene/Scene--multiview_missing0.3.mat
data/Scene/Scene15.mat
```
