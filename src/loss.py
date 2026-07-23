import os
import numpy as np
import torch
import torch.nn.functional as F


def nbd_loss(outputs, partialY,confidence, lamda):
    partialY = torch.tensor(partialY)

    sm_outputs = F.softmax(outputs, dim=1).cuda()
    final_outputs = sm_outputs.to('cuda') *partialY.to('cuda') * confidence.to('cuda')
    average_loss = - torch.log(final_outputs.sum(dim=1)).mean()

    loss_noncon = torch.sum((1. - partialY.to('cuda')) * sm_outputs.to('cuda')**2)

    return average_loss + float(lamda) * loss_noncon


def robust_contrastive_loss(
        img_fea,
        txt_fea,
        pseudo_labels,
        tau=0.1,
        pos_th=0.7):
    """
    Cross-modal contrastive loss WITHOUT pseudo-label mask.
    
    Positive pairs: only homologous pairs (img_i, txt_i)
    Negative pairs: all other samples (cross-modal + intra-modal)
    """
    device = img_fea.device
    B = img_fea.shape[0]

    img = F.normalize(img_fea, p=2, dim=1)
    txt = F.normalize(txt_fea, p=2, dim=1)

    tau = max(float(tau), 1e-12)
    neg_large = -1e9

    sim_i2t = torch.mm(img, txt.t()) / tau  # [B, B]
    sim_t2i = sim_i2t.t()

    sim_i2i = torch.mm(img, img.t()) / tau  # [B, B]
    sim_t2t = torch.mm(txt, txt.t()) / tau  # [B, B]

    sim_i2i_no_diag = sim_i2i.clone()
    sim_i2i_no_diag.fill_diagonal_(neg_large)
    
    sim_t2t_no_diag = sim_t2t.clone()
    sim_t2t_no_diag.fill_diagonal_(neg_large)

    with torch.no_grad():
        pl = F.normalize(pseudo_labels.float().to(device), p=2, dim=1)
        sim = torch.mm(pl, pl.t())
        pos_mask = sim >= float(pos_th)
        pos_mask.fill_diagonal_(True)
    pos_i2t = sim_i2t.masked_fill(~pos_mask, neg_large)  # [B, B]
    pos_t2i = sim_t2i.masked_fill(~pos_mask, neg_large)  # [B, B]

    denom_i2t = torch.cat([sim_i2t, sim_i2i_no_diag], dim=1)  # [B, 2B]
    denom_t2i = torch.cat([sim_t2i, sim_t2t_no_diag], dim=1)  # [B, 2B]

    loss_i2t = -(torch.logsumexp(pos_i2t, dim=1) - torch.logsumexp(denom_i2t, dim=1)).mean()
    loss_t2i = -(torch.logsumexp(pos_t2i, dim=1) - torch.logsumexp(denom_t2i, dim=1)).mean()

    return loss_i2t + loss_t2i


def cross_modal_gram_alignment(img_fea, txt_fea):
    img_norm = F.normalize(img_fea, p=2, dim=1)
    txt_norm = F.normalize(txt_fea, p=2, dim=1)
    G_img = torch.mm(img_norm, img_norm.t())   # [B, B]
    G_txt = torch.mm(txt_norm, txt_norm.t())   # [B, B]
    return F.mse_loss(G_img, G_txt)
