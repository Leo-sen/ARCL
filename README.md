# Rethinking Cross-Modal Retrieval with Real-World Annotations

Implementation of **Ambiguity-Robust Cross-Modal Learning (ARCL)**, presented at AAAI 2027.

[Paper](media/AAAI-27_ARCL.pdf)

Datasets and corresponding noisy partial labels: [Baidu Netdisk (code: `ARCL`)](https://pan.baidu.com/s/1AhYocu3HO0kb0hZXY5goyA?pwd=ARCL) or [Google Drive](https://drive.google.com/file/d/1yadn-GY-siVbtJhw1GZYw5FLFXDMMMd0/view?usp=drive_link)

## Overview

Cross-modal retrieval (CMR) aims to establish semantic associations between data of different modalities. In **cross-modal retrieval with noisy partial labels (NPLCMR)**, each training sample is associated with a candidate label set, and it is allowed that the true label of some samples is absent from the candidate set. To address these challenges, we propose an Ambiguity-Robust Cross-Modal Learning (ARCL) framework that can be trained with noisy partial labels and learn cross-modal representations.

<p align="center">
  <img src="media/noisy-partial-labels.png" width="440" alt="Clean and noisy samples with candidate label sets">
</p>

**Figure 1.** Examples of clean and noisy samples with candidate label sets. The candidate set of the clean sample includes its ground-truth label (tiger), whereas that of the noisy sample excludes its ground-truth label (rhino).

### Framework

![ARCL framework showing the CPM, FNRC, CSA, and CDLP modules](media/framework.png)

**Figure 2.** The framework of the proposed ARCL. The CPM is constructed by aggregating cross-modal predictions across recent epochs, providing robust semantic estimates for downstream modules. FNRC (ℒ<sub>fnrc</sub>) leverages CPM to construct a multi-positive contrastive loss, while CSA (ℒ<sub>csa</sub>) enforces Gram matrix consistency across modalities as a label-free regularizer. CDLP first computes consensus margins to separate clean and noisy samples, and then reconstructs candidate label sets to purify the label space. The refined labels feed back to the next training epoch, enabling iterative improvement.

## Reproduce the experiments

Run the commands below from the **ARCL repository root**, alongside `main.py`. Both the label generator and the training script resolve data paths relative to the working directory.

### Repository layout

```text
../
├── ARCL/                  # Repository root
│   ├── main.py            # Training and retrieval evaluation
│   ├── nets/              # Image and text encoders
│   ├── src/
│   │   ├── partialdataset.py  # Feature and candidate-label loading
│   │   ├── loss.py            # Classification, FNRC, and CSA losses
│   │   └── cdlp.py            # Candidate label reconstruction
│   ├── utils/
│   │   └── generate_noisy_partial_label.py
│   └── media/             # Paper and figures
├── data/                  # Features and candidate-label JSON files for training
│   ├── inria/
│   ├── nus/
│   └── xmedianet2views/
```

### 1. Place the downloaded datasets

Download the precomputed image and text features and, optionally, the supplied candidate-label JSON files. Create a `data` directory **next to** the ARCL repository. Put each feature file and its corresponding JSON files in the same dataset directory.

| Benchmark | Dataset ID | Feature path relative to the repository root | Partial rates |
| --- | --- | --- | --- |
| INRIA-Websearch | `inria` | `../data/inria/INRIA-Websearch.mat` | 0.02, 0.03, 0.04 |
| NUS-WIDE | `nus` | `../data/nus/nus_wide_deep_doc2vec_data_42941.h5py` | 0.2, 0.3, 0.4 |
| XMediaNet | `xmedianet2views` | `../data/xmedianet2views/xmedianet_deep_doc2vec_data.h5py` | 0.02, 0.03, 0.04 |

All three datasets use noise rates of 0.2, 0.3, and 0.4. For example, the INRIA-Websearch run at partial rate 0.02 and noise rate 0.2 expects `../data/inria/inria_pr_0.02_nr_0.2_asym.json`.

### 2. Generate noisy partial labels (optional)

To generate candidate labels yourself, also place the three feature files under `../original_data/`, using the same dataset subdirectories and filenames as in the table. Then run:

```sh
python utils/generate_noisy_partial_label.py
```

The script reads the original training labels in `../original_data/` and writes JSON files to `../data/<dataset-id>/`. Training still reads the feature files from `../data/`. A generation run writes files for all three datasets and replaces existing JSON files with the same names. The generator uses seed 123.

### 3. Train and evaluate

Run a single setting first to verify your installation and data layout:

```sh
python main.py --datasets inria --partial_rates 0.02 --noise_rates 0.2 --log_name arcl_inria
```

Run the full grid for INRIA-Websearch and XMediaNet, then run NUS-WIDE with its own partial rates:

```sh
python main.py --datasets inria xmedianet2views --partial_rates 0.02 0.03 0.04 --noise_rates 0.2 0.3 0.4 --log_name arcl_inria_xmedia
python main.py --datasets nus --partial_rates 0.2 0.3 0.4 --noise_rates 0.2 0.3 0.4 --log_name arcl_nus
```

The script runs every combination of the specified datasets, partial rates, and noise rates. It sets the learning rate, loss weights, and CDLP activation window by dataset. The defaults are seed 123, up to 100 epochs with early stopping, a training batch size of 512, and an evaluation batch size of 256.
