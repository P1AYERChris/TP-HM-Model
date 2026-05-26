[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20390683.svg)](https://doi.org/10.5281/zenodo.20390683)

# TP-HM: Tibetan Plateau Hydrosphere Model

TP-HM is a dual-graph environmental modelling workflow for basin-scale, multivariable hydroclimatic forecasting over the Tibetan Plateau. The workflow combines a river-routing graph with a Granger-screened predictive-dependency graph and uses a distributed multiscale graph neural network for reanalysis-consistent hydroclimatic prediction over HydroBASINS sub-basins.

This repository draft contains the core files used by the manuscript workflow. Large source data, processed tensors, trained model checkpoints, logs, and generated figures are intentionally excluded from git.

## Core Workflow

The minimal manuscript workflow is:

1. Download and aggregate source data from Google Earth Engine or public data providers.
2. Build HydroBASINS-based river-routing inputs.
3. Build screened lagged-dependency graphs.
4. Train TP-HM with the distributed training script.
5. Evaluate the main model and ablation variants.

## File Map

### Data Download

- `download_gee_data.py`

Original Google Earth Engine data-download/export script. This script was developed in a Colab/GEE context and may require Earth Engine authentication and path adjustments before reuse.

### Preprocessing and Graph Construction

- `preprocess.py`
- `watershed_graph.py`
- `dependency_graph.py`
- `dataset.py`

These scripts process HydroBASINS-based sub-basin inputs, aggregate dynamic gridded variables, build river-routing graph inputs, construct screened lagged-dependency graphs, and load multiscale graph/time-series data for training.

### Training

- `config.py`
- `train.py`
- `model.py`
- `dataset.py`

This is the core training chain identified for the manuscript experiments.

Important: `train.py` imports the full model from `model.py`. To run ablations, switch the import to the corresponding `model_no_*.py` file.

### Ablations

- `model_no_multiscale.py`
- `model_no_river.py`
- `model_no_teleconnection.py`

These files support the architecture ablations reported in the manuscript.

### Environment and Scheduler Scripts

- `requirements.txt`
- `requirements_safe.txt`
- `environment.yml`
- `scripts/train_job.sh`
- `scripts/train_job_parallel.sh`
- `scripts/train_8gpu.sh`

The shell scripts are included as examples of cluster execution. Before release, remove or generalize cluster-specific account, node, partition, and local working-directory settings.

## Data Sources

The workflow uses public source datasets, including:

- HydroATLAS / HydroSHEDS BasinATLAS and RiverATLAS v1.0: https://www.hydrosheds.org/page/hydroatlas
- ERA5-Land reanalysis fields
- ERA5 atmospheric pressure-level fields
- MERRA-2 aerosol optical-depth products

Station observations used for localized event checks are subject to the access conditions of their original providers and are not redistributed.

## Installation

Create the environment with Conda:

```bash
conda env create -f environment.yml
conda activate watershed_env
```

Or install the main Python dependencies:

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric should be installed with versions matching the local CUDA environment.

## Usage

Paths in `config.py` are relative by default. Set `TP_HM_DATA_DIR`, `TP_HM_MODEL_DIR`, `TP_HM_OUTPUT_DIR`, or `TP_HM_LOG_DIR` to override locations for your environment.

Preprocessing:

```bash
python preprocess.py
```

Training:

```bash
python train.py
```

Evaluation and figure-generation scripts are not included in this minimal core release unless explicitly added later. The manuscript plotting scripts are maintained separately under the local `code-plt` directory and are not required for the minimal software availability package.

## Release Notes

This draft should be reviewed before GitHub publication:

- Replace local absolute paths in configuration files.
- Confirm `config`, `config`, and `config` imports are consistent.
- Confirm the training script imports the intended full TP-HM model, not an ablation model.
- Remove private cluster details from shell scripts.
- Do not commit data, model checkpoints, logs, or output figures.

## License

Code is released under the MIT License. See `LICENSE`.

## Citation

If you use TP-HM, please cite the archived Zenodo release and the associated manuscript. See `CITATION.cff`.

