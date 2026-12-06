# Rethinking Cross-Modal Retrieval with Real-World Annotations

Implementation of **Ambiguity-Robust Cross-Modal Learning (ARCL)**, presented at AAAI 2027.

[Paper](media/ARCL_CRC.pdf) · [Supplementary material](media/ARCL_Appendix_CRC.pdf) · [Datasets and candidate labels (Baidu Netdisk, code `ARCL`)](https://pan.baidu.com/s/1AhYocu3HO0kb0hZXY5goyA?pwd=ARCL)

## Overview

Cross-modal retrieval ranks items from one modality for a query from another, such as retrieving text for an image. In **cross-modal retrieval with noisy partial labels (NPLCMR)**, each training pair has a set of candidate categories that may include irrelevant labels and omit the true class. ARCL learns image and text representations while refining these candidate sets. The benchmark experiments simulate candidate-label corruption on public image–text datasets.

![Example of a candidate set that contains the true class and one that omits it](media/noisy-partial-labels.png)

### How ARCL trains

![ARCL framework showing the CPM, FNRC, CSA, and CDLP modules](media/framework.png)

1. **Consensus Probability Matrix (CPM)** averages class predictions from images and texts over recent training epochs.
2. **False-Negative-Robust Contrast (FNRC)** uses candidate-masked pseudo-labels to identify additional cross-modal positives. An image and text from the original pair always form a positive.
3. **Cross-Modal Structural Alignment (CSA)** aligns within-modality similarity structures across image and text embeddings without using candidate labels.
4. **Consensus-Driven Label Purification (CDLP)** adds likely missing labels and prunes redundant candidates during a dataset-specific window. The updated candidate sets guide subsequent epochs.

## Reproduce the experiments

Run the commands below from the **ARCL repository root**, alongside `main.py`. Both the label generator and the training script resolve data paths relative to the working directory.

### 1. Set up the environment

Use Python with an NVIDIA GPU and a CUDA-enabled PyTorch installation. Install matching builds of PyTorch and TorchVision for your CUDA environment, then install the remaining dependencies.

```sh
python -m pip install numpy scipy h5py pillow opencv-python
python -c "import torch; print(torch.cuda.is_available())"
```

The CUDA check should print `True`. The training code places tensors directly on CUDA.

### 2. Prepare features and candidate labels

Download the precomputed image and text features and, optionally, the supplied candidate-label JSON files. Create a `data` directory **next to** the ARCL repository. Put each feature file and its corresponding JSON files in the same dataset directory.

| Benchmark | Dataset ID | Feature path relative to the repository root | Partial rates |
| --- | --- | --- | --- |
| INRIA-Websearch | `inria` | `../data/inria/INRIA-Websearch.mat` | 0.02, 0.03, 0.04 |
| NUS-WIDE | `nus` | `../data/nus/nus_wide_deep_doc2vec_data_42941.h5py` | 0.2, 0.3, 0.4 |
| XMediaNet | `xmedianet2views` | `../data/xmedianet2views/xmedianet_deep_doc2vec_data.h5py` | 0.02, 0.03, 0.04 |

All three datasets use noise rates of 0.2, 0.3, and 0.4. For example, the INRIA-Websearch run at partial rate 0.02 and noise rate 0.2 expects `../data/inria/inria_pr_0.02_nr_0.2_asym.json`.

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

### 4. Find the results

- **Training logs** are written to `logs/<log_name>/`. Completed runs report test MAP for image-to-text (I2T) and text-to-image (T2I) retrieval, plus the average across the two directions.
- **Best checkpoints** are written to `ckpt/<log_name>/`. Filenames identify the dataset, partial rate, and noise rate. Use distinct log names for runs you want to keep separately.
