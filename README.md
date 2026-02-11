# AGFN-main Project File Description

## Root Directory
- **`README.md`**: This document, which provides an overview of the project, its purpose, file structure, and usage instructions.

---

##  Data Directory
This directory contains the biological data files required for training and testing. **Note: This is a small, illustrative dataset for demonstration purposes only, not the full dataset.**

- `snp_train.csv` / `snp_test.csv`: SNP genotype data for the training and test sets.
- `phen_train.csv` / `phen_test.csv`: Phenotype data for the training and test sets.
- `gwas_result.csv`: Analysis results from GWAS (Genome-Wide Association Studies).
- `lit_result.csv`: Analysis results from LIT (Literature Integration / Meta-Analysis) methods.
- `pedigree_pca.csv`: PCA features (PC1 to PC10) calculated from pedigree data.

---

## `src/` Source Code Directory
This directory contains the core code for the model and training pipeline.

- **`AGFN.py`**: Core model implementation
  - Defines key components such as `Res_Attn` (Residual + Attention), `iADE` (main model), and `AGFN` (top-level training class).
  - Implements core training logic including forward propagation, loss calculation, and prediction evaluation.

- **`Template.py`**: Base training framework
  - Provides a unified training/testing workflow (e.g., `fit`, `train_or_eval_dataset`).
  - Defines the `MilletDataset` class for loading and organizing multi-source data.

- **`demo.py`**: Main entry point for the project
  - Parses command-line arguments, loads the example data, initializes the model, and starts the training process.
  - To run: `python src/demo.py` (demonstrates the training workflow using the small example dataset).

- **`config.py`**: Global configuration file
  - Stores default hyperparameters for the model and training process (e.g., learning rate, batch size).

- **`utils.py`**: Utility functions library
  - Contains helper functions for data preprocessing, metric calculation, and logging, which support the core training process.