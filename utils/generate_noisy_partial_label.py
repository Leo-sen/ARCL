import json
import os
import h5py
import numpy as np
import scipy.io as sio

SEED = 123
BASE = '../original_data'
OUT_BASE = '../data'

DATASET_CONFIG = {
    'inria': {
        'mat_file': 'INRIA-Websearch.mat',
        'label_key': 'tr_img_lab',
        'partial_rates': [0.02, 0.03, 0.04],
        'noisy_rates': [0.2, 0.3, 0.4],
    },
    'nus': {
        'h5_file': 'nus_wide_deep_doc2vec_data_42941.h5py',
        'label_key': 'train_imgs_labels',
        'partial_rates': [0.2, 0.3, 0.4],
        'noisy_rates': [0.2, 0.3, 0.4],
    },
    'xmedianet2views': {
        'h5_file': 'xmedianet_deep_doc2vec_data.h5py',
        'label_key': 'train_imgs_labels',
        'partial_rates': [0.02, 0.03, 0.04],
        'noisy_rates': [0.2, 0.3, 0.4],
    },
}


def _to_zero_indexed(labels):
    y = np.asarray(labels).copy().reshape(-1).astype(np.int64)
    if y.min() == 1:
        y -= 1
    return y


def _load_train_labels(dataset):
    cfg = DATASET_CONFIG[dataset]
    ds_dir = os.path.join(BASE, dataset)
    if 'mat_file' in cfg:
        data = sio.loadmat(os.path.join(ds_dir, cfg['mat_file']))
        labels = data[cfg['label_key']].reshape(-1).astype(np.int64)
    else:
        with h5py.File(os.path.join(ds_dir, cfg['h5_file']), 'r') as f:
            labels = f[cfg['label_key']][()].reshape(-1).astype(np.int64)
    return _to_zero_indexed(labels)


def _stable_seed(dataset, partial_rate, offset=0):
    """
    Deterministic seed derived from (dataset, partial_rate) rather than a
    global RNG state.
    """
    key = f'{dataset}|{partial_rate:g}|{SEED}|{offset}'
    val = 2166136261
    for ch in key.encode('utf-8'):
        val ^= ch
        val = (val * 16777619) & 0xFFFFFFFF
    return int(val)


def generate_shared_wrong_mask(labels, partial_rate, dataset):
    """
    Generate a wrong-candidate mask shared across all noisy rates for a fixed
    (dataset, partial_rate).  This ensures that the set of wrong candidates is
    *identical* for every nr value, so that only the inclusion/exclusion of the
    true label differs.

    Samples that receive zero wrong candidates under Bernoulli sampling are
    deterministically assigned (true_label + 1) % K to avoid empty sets when
    the true label is later removed.
    """
    y = _to_zero_indexed(labels)
    n, K = len(y), int(y.max() + 1)
    rng = np.random.default_rng(_stable_seed(dataset, partial_rate, offset=11))
    mask = (rng.random((n, K)) < partial_rate)
    mask[np.arange(n), y] = False
    empty = mask.sum(axis=1) == 0
    if empty.any():
        mask[empty, (y[empty] + 1) % K] = True
    return mask.astype(np.float64)


def build_partial_from_shared_wrong(wrong_mask, labels, noisy_rate, dataset, partial_rate):
    """
    Build the final partial-label matrix by copying the wrong mask and then
    deciding per-sample whether to keep the true label.

    For noisy_rate > 0, a per-sample noise score is drawn with a fixed seed
    so that the set of noisy samples is **nested** across rates:
        nr=0.2 noisy set subset nr=0.3 noisy set subset nr=0.4 noisy set.
    """
    y = _to_zero_indexed(labels)
    n = len(y)
    partialY = wrong_mask.copy()
    if noisy_rate > 0:
        rng = np.random.default_rng(_stable_seed(dataset, partial_rate, offset=23))
        keep_true = rng.random(n) >= noisy_rate
        partialY[np.arange(n), y] = keep_true.astype(np.float64)
    else:
        partialY[np.arange(n), y] = 1.0
    return partialY


def _save_as_two_views(path, partialY):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = [partialY.tolist(), partialY.tolist()]
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f)


def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    for dataset, cfg in DATASET_CONFIG.items():
        labels = _load_train_labels(dataset)
        n, K = len(labels), int(labels.max() + 1)
        print(f'\n[{dataset}] samples={n}, classes={K}, '
              f'PRs={cfg["partial_rates"]}, NRs={cfg["noisy_rates"]}')

        out_dir = os.path.join(OUT_BASE, dataset)
        os.makedirs(out_dir, exist_ok=True)

        for pr in cfg['partial_rates']:
            wrong_mask = generate_shared_wrong_mask(labels, pr, dataset)
            for nr in cfg['noisy_rates']:
                partialY = build_partial_from_shared_wrong(wrong_mask, labels, nr, dataset, pr)
                out_path = os.path.join(out_dir, f'{dataset}_pr_{pr:g}_nr_{nr:g}_asym.json')
                _save_as_two_views(out_path, partialY)
                true_removed = 1.0 - partialY[np.arange(n), labels].mean()
                avg_len = partialY.sum(axis=1).mean()
                print(f'  PR={pr}, NR={nr}: noise_rate={true_removed:.4f}, '
                      f'avg_candidates={avg_len:.4f}  ->  {out_path}')

    print(f'\nDone. All files saved under {OUT_BASE}')


if __name__ == '__main__':
    main()
