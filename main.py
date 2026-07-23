import numpy as np
import os
import sys
import json
import re
import argparse
from collections import deque

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
cudnn.benchmark = True

import scipy.spatial
import torch.nn.functional as F
import random

import nets as models
# from utils.config_all import get_config, get_dataset_params
from utils.bar_show import progress_bar
from utils.logger import TeeLogger

from src.partialdataset import cross_modal_dataset
from src.cdlp import CDLP
import src.loss as loss_function


def seed_torch(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fx_calc_map_label(train, train_labels, test, test_label, k=0, metric='cosine'):
    dist = scipy.spatial.distance.cdist(test, train, metric)
    ord = dist.argsort(1)
    numcases = train_labels.shape[0]
    if k == 0:
        k = numcases
    if k == -1:
        ks = [50, numcases]
    else:
        ks = [k]

    def calMAP(_k):
        _res = []
        for i in range(len(test_label)):
            order = ord[i]
            p = 0.0
            r = 0.0
            for j in range(_k):
                if test_label[i] == train_labels[order[j]]:
                    r += 1
                    p += (r / (j + 1))
            if r > 0:
                _res += [p / r]
            else:
                _res += [0]
        return np.mean(_res)

    res = []
    for k in ks:
        res.append(calMAP(k))
    return res


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class EpochLogitBank:
    """
    Store logits aligned by sample index for the last K epochs
    """
    def __init__(self, max_epochs_keep=5):
        self.max_epochs_keep = int(max_epochs_keep)
        self.img_bank = deque(maxlen=self.max_epochs_keep)
        self.txt_bank = deque(maxlen=self.max_epochs_keep)
        self.epoch_bank = deque(maxlen=self.max_epochs_keep)

    def __len__(self):
        return len(self.epoch_bank)

    def push(self, epoch, logits_img, logits_txt):
        self.epoch_bank.append(int(epoch))
        self.img_bank.append(logits_img.detach().clone().cpu())
        self.txt_bank.append(logits_txt.detach().clone().cpu())

    def build_pcc_outputs_list(self, device):
        all_pcc_img = [x.to(device, non_blocking=True) for x in self.img_bank]
        all_pcc_txt = [x.to(device, non_blocking=True) for x in self.txt_bank]
        return [all_pcc_img, all_pcc_txt]

    def get_epochs(self):
        return list(self.epoch_bank)


def reorder_epoch_tensors(index_chunks, tensor_chunks, n_samples, device='cpu'):
    """
    Reorder batch-collected [idx, tensor] to full-dataset fixed order [0..n-1] for one epoch.
    tensor shape: [B, C]
    """
    if len(index_chunks) == 0 or len(tensor_chunks) == 0:
        raise ValueError("Empty index_chunks or tensor_chunks when building epoch logit bank")

    indices = torch.cat(index_chunks, dim=0).long()
    values = torch.cat(tensor_chunks, dim=0)
    out = torch.zeros((n_samples, values.shape[1]), dtype=values.dtype)
    out[indices] = values.cpu()
    return out.to(device)


def compute_consensus_from_bank(logit_bank, num_samples, num_class, extra_entries=None, device='cpu'):
    """
    Compute consensus matrix V[n, k] from logit_bank + extra entries (e.g., current epoch accumulated logits).
    V[i,k] = mean over (epoch, view) of softmax(logits[i])[k]
    """
    total = torch.zeros((num_samples, num_class), device=device)
    count = 0
    for img_logits, txt_logits in zip(logit_bank.img_bank, logit_bank.txt_bank):
        for v_logits in [img_logits, txt_logits]:
            total += F.softmax(v_logits.to(device), dim=1)
            count += 1
    if extra_entries is not None:
        for img_logits, txt_logits in extra_entries:
            for v_logits in [img_logits, txt_logits]:
                total += F.softmax(v_logits.to(device), dim=1)
                count += 1
    if count == 0:
        return None
    return total / count


def main(args, output_dim, num_class, data_name, partial_rate, noisy_rate, rand_num):
    global best_acc, best_epoch
    best_acc = 0
    best_epoch = -1

    best_test_metrics = {
        'epoch': -1,
        'i2t': 0.0,
        't2i': 0.0,
        'avg': -1.0,
    }

    exp_dir = os.path.join("./logs", args.log_name)
    ckpt_dir = os.path.join("./ckpt", args.log_name)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    print('===> Preparing data ...')
    SEED = args.seed
    seed_torch(SEED)

    train_dataset = cross_modal_dataset(data_name, partial_rate, noisy_rate, 'train')

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=False
    )

    valid_dataset = cross_modal_dataset(data_name, partial_rate, noisy_rate, 'valid')
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=True,
        drop_last=False
    )

    test_dataset = cross_modal_dataset(data_name, partial_rate, noisy_rate, 'test')
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=True,
        drop_last=False
    )

    print('===> Building Models..')
    multi_models = []
    n_view = len(train_dataset.train_data)

    for v in range(n_view):
        if v == args.views.index('Img'):
            multi_models.append(
                models.__dict__['ImageNet'](
                    input_dim=train_dataset.train_data[v].shape[1],
                    output_dim=output_dim,
                    num_class=num_class,
                ).cuda()
            )
        elif v == args.views.index('Txt'):
            multi_models.append(
                models.__dict__['TextNet'](
                    input_dim=train_dataset.train_data[v].shape[1],
                    output_dim=output_dim,
                    num_class=num_class,
                ).cuda()
            )
        else:
            multi_models.append(
                models.__dict__['ImageNet'](
                    input_dim=train_dataset.train_data[v].shape[1],
                    output_dim=output_dim,
                    num_class=num_class,
                ).cuda()
            )

    C = torch.Tensor(output_dim, output_dim)
    C = torch.nn.init.orthogonal_(C, gain=1)[:, 0:train_dataset.class_num].cuda()
    C.requires_grad = True

    embedding = torch.eye(train_dataset.class_num).cuda()
    embedding.requires_grad = False

    parameters = [C]
    for v in range(n_view):
        parameters += list(multi_models[v].parameters())

    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(
            parameters, lr=args.lr, momentum=0.9, weight_decay=args.wd
        )
    elif args.optimizer == 'Adam':
        optimizer = optim.Adam(
            parameters, lr=args.lr, betas=[0.5, 0.999], weight_decay=args.wd
        )

    lr_schedu = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.max_epochs, eta_min=0, last_epoch=-1
    )

    all_partial_targets = [
        torch.as_tensor(train_dataset.partial_label[v]).cuda()
        for v in range(n_view)
    ]

    cdlp = CDLP(
        partial_labels=all_partial_targets,
        noisy_rate=noisy_rate,
        separate_noisy_rate_start=getattr(args, 'separate_noisy_rate_start', 0.30),
        separate_noisy_rate_end=getattr(args, 'separate_noisy_rate_end', 0.05),
        cdlp_start_epoch=getattr(args, 'cdlp_start_epoch', 10),
        cdlp_end_epoch=getattr(args, 'cdlp_end_epoch', 20),
    )

    all_true_targets = train_dataset.train_label
    try:
        n_samples = len(all_true_targets[0])
    except Exception:
        n_samples = len(all_true_targets)

    logit_bank = EpochLogitBank(max_epochs_keep=5)

    def set_train():
        for v in range(n_view):
            multi_models[v].train()

    def set_eval():
        for v in range(n_view):
            multi_models[v].eval()

    def train(epoch, current_partial_targets,cdlp_module):
        print(f'\nEpoch: {epoch} / {args.max_epochs}')
        set_train()

        train_loss = 0.
        all_features = [[] for _ in range(n_view)]
        all_outputs = [[] for _ in range(n_view)]
        all_indices = []

        epoch_idx_chunks = []
        epoch_img_logit_chunks = []
        epoch_txt_logit_chunks = []

        for batch_idx, (batches, partial_targets, true_targets, index) in enumerate(train_loader):
            batches = [batches[v].cuda() for v in range(n_view)]
            partial_targets = [current_partial_targets[v][index].cuda() for v in range(n_view)]
            true_targets = [true_targets[v].cuda() for v in range(n_view)]

            norm = C.norm(dim=0, keepdim=True)
            C.data = (C / norm).detach()

            for v in range(n_view):
                multi_models[v].zero_grad()
            optimizer.zero_grad()

            logits0, outputs0 = [multi_models[v](batches[v]) for v in range(n_view)]
            logits = [logits0[0], outputs0[0]]
            outputs = [logits0[1], outputs0[1]]

            for v in range(n_view):
                all_features[v].append(outputs[v].detach().cpu())
                all_outputs[v].append(logits[v].detach().cpu())
            all_indices.extend(index.tolist())

            epoch_idx_chunks.append(index.detach().cpu())
            epoch_img_logit_chunks.append(logits[0].detach().cpu())
            epoch_txt_logit_chunks.append(logits[1].detach().cpu())

            # ── batch-level pseudo labels: use consensus matrix including current accumulated logits ──
            with torch.no_grad():
                epoch_partial_img = reorder_epoch_tensors(epoch_idx_chunks, epoch_img_logit_chunks, n_samples)
                epoch_partial_txt = reorder_epoch_tensors(epoch_idx_chunks, epoch_txt_logit_chunks, n_samples)
                cm = compute_consensus_from_bank(
                    logit_bank, n_samples, num_class,
                    extra_entries=[(epoch_partial_img, epoch_partial_txt)],
                )
            if cm is not None:
                cm_np = cm.numpy()
                full_partial = current_partial_targets[0].detach().cpu().numpy()
                pseudo = cm_np.copy()
                pseudo[full_partial <= 0.5] = 0.0
                row_sum = pseudo.sum(axis=1, keepdims=True)
                pseudo = pseudo / np.maximum(row_sum, 1e-8)
                pseudo_np = pseudo[index.cpu().numpy()]
                pseudo_batch = torch.from_numpy(pseudo_np).cuda().float()
            else:
                pseudo_batch = (F.softmax(logits[0].detach(), dim=1) + F.softmax(logits[1].detach(), dim=1)) / 2.0
            pseudo_batch = pseudo_batch * partial_targets[0]
            pseudo_batch = pseudo_batch / (pseudo_batch.sum(dim=1, keepdim=True) + 1e-8)
            pos_th = getattr(args, 'pseudo_pos_th', 0.8)

            loss_icc = loss_function.robust_contrastive_loss(
                img_fea=outputs[0],
                txt_fea=outputs[1],
                pseudo_labels=pseudo_batch,
                pos_th=pos_th,
                tau=args.tau,
            )

            loss_cca = loss_function.cross_modal_gram_alignment(outputs[0], outputs[1])

            loss_cls_img = loss_function.nbd_loss(
                logits[0], partial_targets[0], pseudo_batch, args.lamda
            )
            loss_cls_txt = loss_function.nbd_loss(
                logits[1], partial_targets[1], pseudo_batch, args.lamda
            )
            loss_cls = loss_cls_img + loss_cls_txt
            
            loss = args.w1 * loss_cls + args.w2 * loss_icc + args.w3 * loss_cca

            if epoch >= 0:
                loss.backward()
                optimizer.step()

            train_loss += loss.item()

            progress_bar(
                batch_idx, len(train_loader),
                f'Loss: {train_loss / (batch_idx + 1):.3f} | LR: {optimizer.param_groups[0]["lr"]:.6f}'
            )

        # ── push full logits after epoch ends ──
        epoch_img_logits_full = reorder_epoch_tensors(epoch_idx_chunks, epoch_img_logit_chunks, n_samples)
        epoch_txt_logits_full = reorder_epoch_tensors(epoch_idx_chunks, epoch_txt_logit_chunks, n_samples)
        logit_bank.push(epoch, epoch_img_logits_full, epoch_txt_logits_full)
        print(f"[EpochBank] buffered epochs = {logit_bank.get_epochs()}")
        consensus_matrix = compute_consensus_from_bank(logit_bank, n_samples, num_class)

        if args.cdlp_end_epoch >= epoch >= args.cdlp_start_epoch:
            pcc_outputs_list = logit_bank.build_pcc_outputs_list(device=torch.device('cuda'))
            print(f"[EpochBank] use logits from epochs: {logit_bank.get_epochs()}")

            epoch_features = [torch.cat(all_features[v]).cuda() for v in range(n_view)]

            consensus_matrix_np = consensus_matrix.numpy() if consensus_matrix is not None else None
            new_partial_labels = cdlp_module(pcc_outputs_list, epoch, consensus_probs=consensus_matrix_np)
            cdlp.partial_labels = new_partial_labels

            return new_partial_labels, train_loss / len(train_loader)

        return current_partial_targets, train_loss / len(train_loader)

    def eval(data_loader, epoch, mode='test'):
        fea, lab = [[] for _ in range(n_view)], [[] for _ in range(n_view)]

        with torch.no_grad():
            if sum([data_loader.dataset.train_data[v].shape[0] != data_loader.dataset.train_data[0].shape[0] for v in range(len(data_loader.dataset.train_data))]) == 0:
                for batch_idx, (batches, partial_targets, true_targets, index) in enumerate(data_loader):
                    batches = [batches[v].cuda() for v in range(n_view)]
                    true_targets = [true_targets[v].cuda() for v in range(n_view)]

                    model_outputs = [multi_models[v](batches[v]) for v in range(n_view)]
                    outputs = [model_outputs[v][1] for v in range(n_view)]

                    for v in range(n_view):
                        fea[v].append(outputs[v])
                        lab[v].append(true_targets[v])

                fea = [torch.cat(fea[v]).cpu().detach().numpy() for v in range(n_view)]
                lab = [torch.cat(lab[v]).cpu().detach().numpy() for v in range(n_view)]
            else:
                for v in range(n_view):
                    count = int(np.ceil(data_loader.dataset.train_data[v].shape[0] / data_loader.batch_size))
                    for ct in range(count):
                        batch = torch.Tensor(data_loader.dataset.train_data[v][ct * data_loader.batch_size: (ct + 1) * data_loader.batch_size]).cuda()
                        true_targets = torch.Tensor(data_loader.dataset.true_label[v][ct * data_loader.batch_size: (ct + 1) * data_loader.batch_size]).long().cuda()
                        _, features = multi_models[v](batch)

                        fea[v].append(features)
                        lab[v].append(true_targets)
        return fea, lab

    def test(epoch):
        global best_acc
        global best_epoch
        set_eval()

        fea, lab = eval(valid_loader, epoch, 'valid')

        MAPs = np.zeros([n_view, n_view])
        val_dict = {}
        print_val_str = 'Validation: '

        for i in range(n_view):
            for j in range(n_view):
                if i == j:
                    continue
                MAPs[i, j] = fx_calc_map_label(
                    fea[j], lab[j], fea[i], lab[i], k=0, metric='cosine'
                )[0]
                key = f'{args.views[i]}2{args.views[j]}'
                val_dict[key] = MAPs[i, j]
                print_val_str = print_val_str + key + f': {val_dict[key]:.3f}\t'

        val_avg = MAPs.sum() / n_view / (n_view - 1.)
        val_dict['avg'] = val_avg
        print_val_str = print_val_str + f'Avg: {val_avg:.3f}'

        print_test_str = ''

        print(print_val_str)
        if val_avg > best_acc:
            best_epoch = epoch
            best_acc = val_avg

            fea, lab = eval(test_loader, epoch, 'test')

            MAPs = np.zeros([n_view, n_view])
            test_dict = {}
            print_test_str = 'Test: '
            for i in range(n_view):
                for j in range(n_view):
                    if i == j:
                        continue
                    MAPs[i, j] = fx_calc_map_label(
                        fea[j], lab[j], fea[i], lab[i], k=0, metric='cosine'
                    )[0]
                    key = f'{args.views[i]}2{args.views[j]}'
                    test_dict[key] = MAPs[i, j]
                    print_test_str = print_test_str + key + f': {test_dict[key]:.3f}\t'

            test_avg = MAPs.sum() / n_view / (n_view - 1.)
            print_test_str = print_test_str + f'Avg: {test_avg:.3f}'
            test_dict['avg'] = test_avg

            i2t_score = 0.0
            t2i_score = 0.0
            if n_view >= 2:
                img_idx = args.views.index('Img') if 'Img' in args.views else 0
                txt_idx = args.views.index('Txt') if 'Txt' in args.views else 1
                i2t_score = float(MAPs[img_idx, txt_idx])
                t2i_score = float(MAPs[txt_idx, img_idx])

            if float(test_avg) > best_test_metrics['avg']:
                best_test_metrics['epoch'] = int(epoch)
                best_test_metrics['i2t'] = i2t_score
                best_test_metrics['t2i'] = t2i_score
                best_test_metrics['avg'] = float(test_avg)

            print(print_test_str)

            save_checkpoint({
                'epoch': epoch,
                'best_acc': best_acc,
                'models_state_dict': [m.state_dict() for m in multi_models],
                'C': C.detach().cpu(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, ckpt_dir, data_name, partial_rate, noisy_rate)

        return val_dict, print_val_str, print_test_str, val_avg

    def save_checkpoint(state, ckpt_dir, data_name, partial_rate, noisy_rate):
        filename = os.path.join(ckpt_dir, f'best_model_{data_name}_pr{partial_rate}_nr{noisy_rate}.pth')
        torch.save(state, filename)
        print(f"✓ Best model saved: {filename}")

    log_file_path = os.path.join(exp_dir, f"data_{data_name}_pr_{partial_rate}_nr_{noisy_rate}.txt")

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    tee_out = TeeLogger(log_file_path, orig_stdout)
    sys.stdout = tee_out

    early_stopping = EarlyStopping(patience=args.early_stop_patience, min_delta=0.0001, mode='max')

    try:
        print("=" * 90)
        print(f"Experiment dir: {exp_dir}")
        print(f"Dataset={data_name}, PR={partial_rate}, NR={noisy_rate}, seed={args.seed}, lr={args.lr}, w1={args.w1}, w2={args.w2}, w3={args.w3}, lamda={args.lamda}")
        print("=" * 90)

        for epoch in range(args.max_epochs):
            all_partial_targets, train_loss = train(epoch, all_partial_targets,cdlp)
            lr_schedu.step(epoch)
            print(f"Current LR: {optimizer.param_groups[0]['lr']:.6f}")

            test_dict, print_val_str, print_test_str, val_avg = test(epoch + 1)

            if early_stopping(val_avg):
                print(f"\n{'='*70}")
                print(f"Early stopping triggered at epoch {epoch}!")
                print(f"Best validation accuracy: {early_stopping.best_score:.3f}")
                print(f"{'='*70}\n")
                break

        best_metrics = {
            'best_accuracy': best_acc,
            'best_epoch': best_epoch
        }

        print(f"\nTraining complete! Best Acc: {best_acc:.3f} at Epoch {best_epoch}")
        print(f"Best test results: epoch={best_test_metrics['epoch']}, "
              f"I2T={best_test_metrics['i2t']:.3f}, "
              f"T2I={best_test_metrics['t2i']:.3f}, "
              f"AVG={best_test_metrics['avg']:.3f}")
        print(f"Complete training log: {log_file_path}")
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        tee_out.close()

    if os.path.exists(log_file_path) and best_test_metrics['avg'] >= 0:
        renamed_log_file_path = os.path.join(
            exp_dir,
            f"data_{data_name}_pr_{partial_rate}_nr_{noisy_rate}"
            f"___I2T___{best_test_metrics['i2t']:.3f}"
            f"___T2I___{best_test_metrics['t2i']:.3f}"
            f"___AVG___{best_test_metrics['avg']:.3f}.txt"
        )
        if os.path.abspath(log_file_path) != os.path.abspath(renamed_log_file_path):
            os.replace(log_file_path, renamed_log_file_path)
        print(f"✓ Training log renamed: {renamed_log_file_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--datasets", nargs='+', default=['inria', 'xmedianet2views'])
    parser.add_argument("--partial_rates", nargs='+', default=[0.02, 0.03, 0.04])
    parser.add_argument("--noise_rates", nargs='+', default=[0.2, 0.3, 0.4])

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--wd', type=float, default=0)
    parser.add_argument('--train_batch_size', type=int, default=512)
    parser.add_argument('--eval_batch_size', type=int, default=256)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--optimizer', type=str, default='Adam')
    parser.add_argument('--seed', type=int, default=123)

    parser.add_argument('--early_stop_patience', type=int, default=20)

    parser.add_argument('--tau', type=float, default=1.)
    parser.add_argument('--views', nargs='+', default=['Img', 'Txt'])
    parser.add_argument('--w1', type=float, default=1)
    parser.add_argument('--w2', type=float, default=0.5)
    parser.add_argument('--w3', type=float, default=0.5)
    parser.add_argument('--lamda', default=0.5, type=float)
    parser.add_argument('--log_name', default='arcl', type=str)

    parser.add_argument('--cdlp_start_epoch', type=int, default=10)
    parser.add_argument('--cdlp_end_epoch', type=int, default=20)
    parser.add_argument('--separate_noisy_rate_start', type=float, default=0.30)
    parser.add_argument('--separate_noisy_rate_end', type=float, default=0.05)

    args = parser.parse_args()

    for dataset in args.datasets:
        if dataset == 'inria':
            args.lr = 1e-4
            args.w2 = 0.1
            args.w3 = 1
            args.cdlp_start_epoch = 10
            args.cdlp_end_epoch = 20
            num_class = 100
            output_dim = 100
        elif dataset == 'nus':
            args.lr = 1e-4
            args.w2 = 0.5
            args.w3 = 0.5
            args.cdlp_start_epoch = 5
            args.cdlp_end_epoch = 15
            num_class = 10
            output_dim = 10
        elif dataset == 'xmedianet2views':
            args.lr = 2e-4
            args.w2 = 0.5
            args.w3 = 0.3
            args.cdlp_start_epoch = 15
            args.cdlp_end_epoch = 25
            num_class = 200
            output_dim = 200
        
        partial_rate_list = args.partial_rates
        noise_rate_list = args.noise_rates
        for partial_rate in partial_rate_list:
            for noisy_rate in noise_rate_list:
                print("\n" + "="*70)
                print(f"Dataset: {dataset}, PR: {partial_rate}, NR: {noisy_rate}")
                print(f"Config: lr={args.lr}, wd={args.wd}, bs={args.train_batch_size}")
                print("="*70 + "\n")

                main(args, output_dim, num_class, dataset, float(partial_rate), float(noisy_rate), args.seed)
