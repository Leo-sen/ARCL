import numpy as np
import torch
import torch.nn.functional as F


def _labels_to_index(labels):
    labels = np.asarray(labels)
    if labels.ndim == 2 and labels.shape[1] > 1:
        return labels.argmax(axis=1).astype(np.int64)
    labels = labels.reshape(-1).astype(np.int64)
    if labels.min() == 1:
        labels = labels - 1
    return labels


class CDLP:
    def __init__(self, partial_labels, true_labels=None, noisy_rate=0.0, min_keep=2,
                 separate_noisy_rate_start=0.30,
                 separate_noisy_rate_end=0.05,
                 cdlp_start_epoch=5,
                 cdlp_end_epoch=15,
                 prune_margin_gap=0.1):
        if isinstance(partial_labels, (list, tuple)):
            self.partial_labels = torch.stack(partial_labels).mean(dim=0).cpu().numpy().astype(np.float32)
        else:
            self.partial_labels = np.asarray(partial_labels, dtype=np.float32).copy()
        if true_labels is not None:
            self.true_labels = _labels_to_index(true_labels)
        else:
            self.true_labels = None
        self.min_keep = int(min_keep)
        self.separate_noisy_rate_start = float(np.clip(separate_noisy_rate_start, 0.0, 1.0))
        self.separate_noisy_rate_end = float(np.clip(separate_noisy_rate_end, 0.0, 1.0))
        self.cdlp_start_epoch = int(cdlp_start_epoch)
        self.cdlp_end_epoch = int(max(cdlp_start_epoch + 1, cdlp_end_epoch))
        self.prune_margin_gap = float(prune_margin_gap)
        self.partial_labels_new = None
        self._consensus_probs = None

    def __call__(self, outputs_list, epoch, consensus_probs):
        if isinstance(self.partial_labels, (list, tuple)):
            self.partial_labels = torch.stack(self.partial_labels).mean(dim=0).cpu().numpy().astype(np.float32)

        img_list, txt_list = outputs_list
        img_logits = torch.stack(img_list).mean(dim=0)
        txt_logits = torch.stack(txt_list).mean(dim=0)
        view_logits = torch.stack([img_logits, txt_logits])

        self.reconstruct(
            epoch=epoch,
            view_logits_list=view_logits,
            consensus_probs=consensus_probs,
        )

        new_pl = torch.from_numpy(self.partial_labels).float()
        self.partial_labels_new = [new_pl.clone() for _ in range(2)]
        return self.partial_labels_new

    def _separate(self, sample_metric, epoch=0):
        n = len(sample_metric)
        if n == 0:
            z = np.zeros(0, dtype=bool)
            return z, z, z

        metric = np.asarray(sample_metric, dtype=np.float64).reshape(-1)
        metric = np.nan_to_num(metric, nan=0.0, posinf=1000.0, neginf=-1000.0)
        metric = np.clip(metric, -1000.0, 1000.0)
        x = metric.reshape(-1, 1)

        t = (float(epoch) - self.cdlp_start_epoch) / max(self.cdlp_end_epoch - self.cdlp_start_epoch, 1.0)
        t = float(np.clip(t, 0.0, 1.0))
        noisy_rate = self.separate_noisy_rate_start + (self.separate_noisy_rate_end - self.separate_noisy_rate_start) * t
        noisy_rate = float(np.clip(noisy_rate, 0.0, 1.0))

        clean_prob = None
        rank = np.argsort(np.argsort(metric))
        clean_prob = 1.0 - rank / max(n - 1, 1)

        n_noisy = int(np.clip(round(noisy_rate * n), 0, n))
        order = np.argsort(clean_prob)
        noisy_idx = order[:n_noisy] if n_noisy > 0 else order[:0]
        clean_idx = order[n_noisy:]
        clean = np.zeros(n, dtype=bool)
        noisy = np.zeros(n, dtype=bool)
        clean[clean_idx] = True
        noisy[noisy_idx] = True
        return clean, noisy

    def _consensus_margin(self, sample_idx, old):
        cand = np.where(old[sample_idx] > 0.5)[0]
        noncand = np.where(old[sample_idx] < 0.5)[0]
        if len(noncand) == 0 or len(cand) == 0:
            return 0.0
        consensus = self._consensus_probs[sample_idx]
        return float(np.max(consensus[noncand]) - np.max(consensus[cand]))

    def reconstruct(self, epoch, view_logits_list, consensus_probs):
        fused_logits = view_logits_list.detach().float().cpu().numpy().astype(np.float64).mean(axis=0)

        old = self.partial_labels.astype(np.float32)
        n, k = old.shape
        self._consensus_probs = consensus_probs

        metric = np.array([self._consensus_margin(i, old) for i in range(n)])
        clean_mask, noisy_mask = self._separate(metric, epoch=epoch)

        new = old.copy()

        for i in np.where(noisy_mask)[0]:
            noncand_idx = np.where(new[i] < 0.5)[0]
            if noncand_idx.size == 0:
                continue
            probs = self._consensus_probs[i, noncand_idx]
            best = int(np.argmax(probs))
            a = int(noncand_idx[best])
            new[i, a] = 1.0
        
        for i in range(n):
            cand_idx = np.where(new[i] > 0.5)[0]
            if cand_idx.size <= self.min_keep:
                continue
            probs = self._consensus_probs[i, cand_idx]
            worst = int(np.argmin(probs))
            r = int(cand_idx[worst])
            remaining = cand_idx[cand_idx != r]
            cvals_rem = self._consensus_probs[i, remaining]
            max_cval_rem = float(np.max(cvals_rem))
            cval_r = float(self._consensus_probs[i, r])
            gap = self.prune_margin_gap * max_cval_rem
            if max_cval_rem - cval_r > gap:
                new[i, r] = 0.0

        empty = new.sum(axis=1) <= 0
        if empty.any():
            top1 = np.argmax(fused_logits[empty], axis=1)
            new[empty] = 0.0
            new[np.where(empty)[0], top1] = 1.0

        self.partial_labels = new.astype(np.float32)
        return self.partial_labels.copy()
