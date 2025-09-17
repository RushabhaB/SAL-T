# SAL-T: A Transformer-Based Approach for Wideband Direction of Arrival Estimation

This repository contains the PyTorch implementation of SAL-T, a novel Transformer-based deep learning model for wideband Direction of Arrival (DOA) estimation. It also includes implementations of other classical and deep learning-based DOA estimation algorithms for comparison.

## Table of Contents

- [Features](#features)
- [Models Implemented](#models-implemented)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Training a Model](#training-a-model)
  - [Testing a Model](#testing-a-model)
- [File Structure](#file-structure)
- [To-Do](#to-do)

## Features

-   **Wideband DOA Estimation:** The models are designed to work with wideband signals, which are more realistic in real-world scenarios.
-   **Deep Learning Models:** A Transformer-based architecture that can effectively learn the complex relationships between the received signals and the DOA of the sources.
-   **Classical Algorithms:** Implementations of classical DOA estimation algorithms like TOPS and ISSM for benchmarking.
-   **Synthetic Data Generation:** A flexible data generation pipeline to create synthetic wideband DOA datasets with various configurations.
-   **Modular and Extensible:** The code is organized in a modular way, making it easy to experiment with different models, loss functions, and training configurations.

## Models Implemented

### Deep Learning Models

-   **SAL-T (MultiBandDOAEstimator):** A Transformer-based model for wideband DOA estimation. It processes the signals from different sub-bands and uses a Transformer encoder to estimate the DOAs.
-   **SnapTF:** A Transformer-based model for narrowband DOA estimation.

### Classical Algorithms

-   **ASF-SBL:** An implementation of the ASF-SBL algorithm.
-   **TOPS (Test of Orthogonality of Projected Subspaces):** A subspace-based algorithm for wideband DOA estimation.
-   **ISSM (Incoherent Signal Subspace Method):** Another subspace-based algorithm for wideband DOA estimation.

## Getting Started

### Prerequisites

-   Python 3.8+
-   PyTorch
-   NumPy
-   SciPy
-   Matplotlib
-   tqdm

### Installation

1.  Clone the repository:
    ```bash
    git clone [https://github.com/your-username/SAL-T.git](https://github.com/your-username/SAL-T.git)
    cd SAL-T
    ```
2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Training a Model

To train a model, you can use the `main.py` script. You can specify the model, training parameters, and dataset configurations as command-line arguments.

```bash
python main.py --model MultiBandDOA_Shared_L_sb_3_L_DoA_4 --train_data 200 --val_data 60 --batch_size 4096 --mu 0.5 --mu_epoch 50 --n_sources_train 1 2 3 4 5 6 7 8 9
