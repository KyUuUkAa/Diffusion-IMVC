import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import scipy.io as sio
import random
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import normalized_mutual_info_score, silhouette_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
import sys
import csv

class Tee:
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log = open(file_path, 'w', encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

def set_global_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"\n🔒 全局随机种子已锁定: {seed}")

def plot_tsne(features, labels, preds, save_path="tsne.png", title="Ours (Latent Diffusion)"):

    perplexity_val = min(30, max(5, len(labels) // 10))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity_val, max_iter=1000)
    X_embedded = tsne.fit_transform(features)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)

    cmap_choice = 'tab20'

    ax1.scatter(X_embedded[:, 0], X_embedded[:, 1], c=labels,
                cmap=cmap_choice, s=14, alpha=0.75, edgecolors='none')
    ax1.set_title("Ground Truth Labels", fontsize=11, fontweight='bold', pad=8)
    ax1.set_facecolor('white')

    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

    ax2.scatter(X_embedded[:, 0], X_embedded[:, 1], c=preds,
                cmap=cmap_choice, s=14, alpha=0.75, edgecolors='none')
    ax2.set_title("Clustering Predictions", fontsize=11, fontweight='bold', pad=8)
    ax2.set_facecolor('white')

    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)

    fig.suptitle(title, fontsize=13, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"📊 完美对齐的双子图 t-SNE 已成功保存至: {save_path}")

def plot_dual_axis_curve(losses, accs, save_path="training_curve.png"):
    epochs = np.arange(1, len(losses) + 1)

    fig, ax1 = plt.subplots(figsize=(6, 4.5), dpi=150)
    ax1.set_facecolor('#EAEAF2')
    ax1.grid(True, color='white', linestyle='-', linewidth=1)

    line1, = ax1.plot(epochs, accs, color='#E41A1C', label='ACC', linewidth=2)
    ax1.set_xlabel('Iteration number', fontsize=12, fontweight='bold', labelpad=8)
    ax1.set_ylabel('ACC', fontsize=12, fontweight='bold')
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(1, len(losses))

    ax2 = ax1.twinx()
    line2, = ax2.plot(epochs, losses, color='#377EB8', label='Loss', linewidth=2)
    ax2.set_ylabel('Loss', fontsize=12, fontweight='bold')

    loss_min, loss_max = min(losses), max(losses)
    padding = 0.1 * (loss_max - loss_min) if loss_max != loss_min else 0.1
    ax2.set_ylim(loss_min - padding, loss_max + padding)
    ax2.yaxis.set_major_locator(ticker.LinearLocator(len(ax1.get_yticks())))

    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='lower right', bbox_to_anchor=(0.95, 0.15),
               facecolor='white', edgecolor='none', framealpha=0.8)

    for spine in list(ax1.spines.values()) + list(ax2.spines.values()):
        spine.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"📊 训练曲线图已保存至: {save_path}")

def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size): w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return w[row_ind, col_ind].sum() / y_pred.size

def evaluate_metrics(y_true, y_pred, features=None):
    acc = cluster_acc(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    cm = contingency_matrix(y_true, y_pred)
    pur = np.sum(np.amax(cm, axis=0)) / np.sum(cm)
    sil = 0.0
    if features is not None and len(np.unique(y_pred)) > 1:
        sil = silhouette_score(features, y_pred)
    return acc, nmi, pur, ari, sil

def target_distribution(q):
    weight = q**2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()

def compute_cluster_ambiguity(q, eps=1e-8):
    q_detach = q.detach()
    B, K = q_detach.shape
    if B == 0:
        empty = torch.empty(0, device=q.device)
        return empty, empty, empty

    entropy = -(q_detach * torch.log(q_detach + eps)).sum(dim=1)
    entropy_norm = entropy / max(math.log(max(K, 2)), eps)
    entropy_norm = entropy_norm.clamp(0.0, 1.0)

    if K >= 2:
        top2_vals = torch.topk(q_detach, k=2, dim=1).values
        margin = (top2_vals[:, 0] - top2_vals[:, 1]).clamp(0.0, 1.0)
    else:
        margin = torch.ones(B, device=q.device)

    cluster_ambiguity = 0.5 * entropy_norm + 0.5 * (1.0 - margin)
    return cluster_ambiguity.clamp(0.0, 1.0), entropy_norm, margin

def create_counterfactual_missing_mask(mask, seed=42):
    original_device = mask.device
    mask_cpu = mask.detach().to('cpu').clone()
    perturbed = mask_cpu.clone()
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int(seed))

    for i in range(mask_cpu.shape[0]):
        visible = torch.nonzero(mask_cpu[i] > 0, as_tuple=False).view(-1)
        if visible.numel() <= 1:
            continue
        pos = torch.randint(
            low=0,
            high=visible.numel(),
            size=(1,),
            generator=generator,
        ).item()
        perturbed[i, visible[pos]] = 0

    return perturbed.to(original_device)

def compute_missingness_ambiguity(
    model,
    x_f,
    mask_f,
    base_H,
    base_Q,
    seed=42,
    h_weight=0.5,
    q_weight=0.5,
    eps=1e-8,
):
    perturbed_mask = create_counterfactual_missing_mask(mask_f, seed=seed)
    with torch.no_grad():
        H_cf, Q_cf = model(
            [x.to(base_H.device) for x in x_f],
            perturbed_mask.to(base_H.device),
            mode='infer'
        )

    h_instability = 0.5 * (
        1.0 - F.cosine_similarity(base_H, H_cf, dim=1)
    )
    h_instability = h_instability.clamp(0.0, 1.0)

    q_instability = js_divergence_per_sample(base_Q, Q_cf)
    q_instability = (q_instability / math.log(2.0)).clamp(0.0, 1.0)

    missing_ambiguity = (
        float(h_weight) * h_instability
        + float(q_weight) * q_instability
    ).clamp(0.0, 1.0)

    single_visible = mask_f.detach().sum(dim=1) <= 1
    if single_visible.any():
        neutral = missing_ambiguity[~single_visible].mean() if (~single_visible).any() else torch.tensor(
            0.5, device=missing_ambiguity.device
        )
        missing_ambiguity = missing_ambiguity.clone()
        missing_ambiguity[single_visible.to(missing_ambiguity.device)] = neutral

    return (
        missing_ambiguity.detach(),
        h_instability.detach(),
        q_instability.detach(),
        perturbed_mask.detach(),
    )

def build_dual_source_kl_weights(
    q,
    missing_ambiguity,
    mode='cluster_hard',
    ambiguous_ratio=0.1,
    cluster_weight=0.5,
    missing_weight=0.5,
    gamma_cluster=2.0,
    gamma_missing=2.0,
    eps=1e-8,
):
    mode = str(mode).lower()
    valid_modes = {
        'all', 'cluster_hard', 'missing_hard',
        'dual_hard', 'dual_weighted', 'dual_hybrid'
    }
    if mode not in valid_modes:
        raise ValueError(f'未知 ambiguity_mode={mode}，可选 {sorted(valid_modes)}')

    cluster_ambiguity, entropy_norm, margin = compute_cluster_ambiguity(q, eps=eps)
    missing_ambiguity = missing_ambiguity.detach().to(q.device).clamp(0.0, 1.0)

    weight_sum = float(cluster_weight) + float(missing_weight)
    if weight_sum <= 0:
        raise ValueError('cluster_weight + missing_weight 必须大于 0。')
    wc = float(cluster_weight) / weight_sum
    wm = float(missing_weight) / weight_sum
    dual_ambiguity = (wc * cluster_ambiguity + wm * missing_ambiguity).clamp(0.0, 1.0)

    B = q.shape[0]
    hard_mask = torch.ones(B, device=q.device)
    selected_score = None

    if mode == 'cluster_hard':
        selected_score = cluster_ambiguity
    elif mode == 'missing_hard':
        selected_score = missing_ambiguity
    elif mode in {'dual_hard', 'dual_hybrid'}:
        selected_score = dual_ambiguity

    if selected_score is not None and ambiguous_ratio > 0 and B > 1:
        num_ambiguous = min(int(B * float(ambiguous_ratio)), B - 1)
        if num_ambiguous > 0:
            ambiguous_idx = torch.topk(
                selected_score,
                k=num_ambiguous,
                largest=True,
            ).indices
            hard_mask[ambiguous_idx] = 0.0

    continuous_weight = torch.exp(
        -float(gamma_cluster) * cluster_ambiguity
        -float(gamma_missing) * missing_ambiguity
    )

    if mode == 'all':
        kl_weights = torch.ones_like(hard_mask)
    elif mode in {'cluster_hard', 'missing_hard', 'dual_hard'}:
        kl_weights = hard_mask
    elif mode == 'dual_weighted':
        kl_weights = continuous_weight
    else:
        kl_weights = hard_mask * continuous_weight

    reliable_mask = (hard_mask > 0).float()
    reliable_idx = torch.nonzero(reliable_mask > 0, as_tuple=False).view(-1)
    ambiguous_idx = torch.nonzero(reliable_mask <= 0, as_tuple=False).view(-1)

    return {
        'kl_weights': kl_weights.detach(),
        'reliable_mask': reliable_mask.detach(),
        'reliable_idx': reliable_idx,
        'ambiguous_idx': ambiguous_idx,
        'cluster_ambiguity': cluster_ambiguity.detach(),
        'missing_ambiguity': missing_ambiguity.detach(),
        'dual_ambiguity': dual_ambiguity.detach(),
        'entropy_norm': entropy_norm.detach(),
        'margin': margin.detach(),
    }

def weighted_kl_divergence(p, q, sample_weights, eps=1e-8):
    p_safe = p.clamp(min=eps)
    q_safe = q.clamp(min=eps)
    kl_per_sample = (
        p_safe * (torch.log(p_safe) - torch.log(q_safe))
    ).sum(dim=1)
    weights = sample_weights.detach().to(q.device).clamp(min=0.0)
    denom = weights.sum().clamp(min=eps)
    return (weights * kl_per_sample).sum() / denom

def compute_reliable_index_by_ambiguity(q, ambiguous_ratio=0.0, eps=1e-8):
    zeros = torch.zeros(q.shape[0], device=q.device)
    result = build_dual_source_kl_weights(
        q,
        missing_ambiguity=zeros,
        mode='cluster_hard',
        ambiguous_ratio=ambiguous_ratio,
        cluster_weight=1.0,
        missing_weight=0.0,
        eps=eps,
    )
    ambiguous_mask = 1.0 - result['reliable_mask']
    return (
        result['reliable_idx'],
        result['ambiguous_idx'],
        result['reliable_mask'],
        ambiguous_mask,
        result['entropy_norm'],
        result['margin'],
        result['cluster_ambiguity'],
    )

def info_nce_loss(features, common_H, temperature=0.7):
    features, common_H = F.normalize(features, dim=1), F.normalize(common_H, dim=1)
    logits = torch.matmul(features, common_H.T) / temperature
    labels = torch.arange(features.shape[0], device=features.device)
    return F.cross_entropy(logits, labels)

def info_nce_loss_per_sample(features, common_H, temperature=0.7):
    features = F.normalize(features, dim=1)
    common_H = F.normalize(common_H, dim=1)
    logits = torch.matmul(features, common_H.T) / temperature
    labels = torch.arange(features.shape[0], device=features.device)
    return F.cross_entropy(logits, labels, reduction='none')

def js_divergence_per_sample(p, q, eps=1e-8):
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    p = p / p.sum(dim=1, keepdim=True).clamp(min=eps)
    q = q / q.sum(dim=1, keepdim=True).clamp(min=eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p) - torch.log(m))).sum(dim=1)
    kl_qm = (q * (torch.log(q) - torch.log(m))).sum(dim=1)
    return 0.5 * (kl_pm + kl_qm)

def attention(q, k, v, d_k, mask=None, dropout=None):
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        mask_4d = mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(mask_4d.to(torch.bool), torch.finfo(scores.dtype).min)
    attn_probs = F.softmax(scores, dim=-1)
    if dropout is not None: attn_probs = dropout(attn_probs)
    return torch.matmul(attn_probs, v)

class MultiViewAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model, self.num_heads, self.d_k = d_model, num_heads, d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        bs, num_views, _ = x.shape
        Q = self.W_q(x).view(bs, num_views, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(bs, num_views, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(bs, num_views, self.num_heads, self.d_k).transpose(1, 2)
        context = attention(Q, K, V, self.d_k, mask, self.attn_dropout)
        context = context.transpose(1, 2).contiguous().view(bs, num_views, self.d_model)
        return self.out_proj(context)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.2):
        super().__init__()
        self.attention = MultiViewAttention(d_model, num_heads, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        x = x + self.ffn(self.norm2(x))
        return x

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__(); self.dim = dim; self.max_period = max_period
    def forward(self, timesteps):
        half_dim = self.dim // 2
        exponent = -math.log(self.max_period) * torch.arange(start=0, end=half_dim, device=timesteps.device).float() / (half_dim - 1)
        weights = torch.exp(exponent)
        args = timesteps[:, None].float() * weights[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return nn.functional.pad(embedding, (0, 1)) if self.dim % 2 == 1 else embedding

class ResBlock_AdaLN_Pro(nn.Module):
    def __init__(self, dim, cond_dim, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim), nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_params = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim * 2))
        nn.init.constant_(self.ada_params[-1].weight, 0)
        nn.init.constant_(self.ada_params[-1].bias, 0)

    def forward(self, x, c):
        scale, shift = self.ada_params(c).chunk(2, dim=-1)
        h = self.norm(x) * (1 + scale) + shift
        return x + self.proj(h)

class DiffusionNet(nn.Module):
    def __init__(self, target_dim=768, cond_dim=768, time_emb_dim=128, hidden_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(time_emb_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        self.joint_cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.input_proj = nn.Linear(target_dim + cond_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock_AdaLN_Pro(dim=hidden_dim, cond_dim=hidden_dim) for _ in range(4)])
        self.final_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim, elementwise_affine=False), nn.SiLU(), nn.Linear(hidden_dim, target_dim)
        )

    def forward(self, x, t_emb, c):
        t_feat = self.time_mlp(t_emb)
        c_feat = self.cond_proj(c)
        combined_cond = self.joint_cond_mlp(torch.cat([t_feat, c_feat], dim=-1))
        h = self.input_proj(torch.cat([x, c], dim=-1))
        for block in self.blocks: h = block(h, combined_cond)
        return self.final_layer(h)

class LatentDiffusionManager(nn.Module):
    def __init__(self, d_model, device, n_steps=50, s=0.008):
        super().__init__()
        self.n_steps, self.device, self.d_model = n_steps, device, d_model
        t = torch.linspace(0, n_steps, n_steps + 1)
        f_t = torch.cos(((t / n_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod_raw = f_t / f_t[0]
        betas = 1.0 - (alphas_cumprod_raw[1:] / alphas_cumprod_raw[:-1])
        betas = torch.clip(betas, min=0.0001, max=0.999)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.time_embedder = SinusoidalPositionEmbeddings(dim=128)
        self.denoiser = DiffusionNet(target_dim=d_model, cond_dim=d_model, time_emb_dim=128, hidden_dim=256)

    def _prepare_condition(self, H, condition, condition_mode):
        if condition is None:
            return torch.zeros_like(H, device=H.device)
        if condition_mode == 'direction_detach':
            return (condition - H).detach()
        if condition_mode == 'direction':
            return condition - H
        if condition_mode == 'center':
            return condition.detach()
        if condition_mode == 'center_grad':
            return condition
        raise ValueError(f"未知 condition_mode: {condition_mode}")

    def get_loss(self, H, condition=None, reduction='mean', condition_mode='direction_detach'):
        t = torch.randint(0, self.n_steps, (H.shape[0],), device=H.device)
        noise = torch.randn_like(H)
        alpha_bar = self.alphas_cumprod[t].reshape(-1, 1)
        H_noisy = alpha_bar.sqrt() * H + (1.0 - alpha_bar).sqrt() * noise
        cond = self._prepare_condition(H, condition, condition_mode)
        predicted_noise = self.denoiser(H_noisy, self.time_embedder(t), cond)
        loss_per_sample = F.mse_loss(
            predicted_noise, noise, reduction='none'
        ).mean(dim=1)
        if reduction == 'none':
            return loss_per_sample
        if reduction == 'sum':
            return loss_per_sample.sum()
        return loss_per_sample.mean()

    def get_loss_and_denoised(
        self,
        H,
        condition=None,
        condition_mode='direction_detach',
        t_min=0,
        t_max=None,
    ):
        low = max(0, int(t_min))
        high = self.n_steps if t_max is None else min(self.n_steps, int(t_max))
        if high <= low:
            raise ValueError(
                f"非法 CDC 时间步范围: t_min={t_min}, t_max={t_max}, n_steps={self.n_steps}"
            )

        t = torch.randint(low, high, (H.shape[0],), device=H.device)
        noise = torch.randn_like(H)
        alpha_bar = self.alphas_cumprod[t].reshape(-1, 1)
        sqrt_alpha = alpha_bar.sqrt().clamp(min=1e-4)
        sqrt_one_minus_alpha = (1.0 - alpha_bar).sqrt()

        H_noisy = sqrt_alpha * H + sqrt_one_minus_alpha * noise
        cond = self._prepare_condition(H, condition, condition_mode)
        predicted_noise = self.denoiser(H_noisy, self.time_embedder(t), cond)

        noise_loss_per_sample = F.mse_loss(
            predicted_noise, noise, reduction='none'
        ).mean(dim=1)

        H0_pred = (
            H_noisy - sqrt_one_minus_alpha * predicted_noise
        ) / sqrt_alpha

        return noise_loss_per_sample, H0_pred

class Stable_SOTA_Model(nn.Module):
    def __init__(self, d_list, d_model=768, n_layers=2, heads=4, dropout=0.2,
                 device='cuda', n_clusters=10, ablation_mode='full',
                 diff_condition_mode='direction_detach', drop_condition_prob=0.0,
                 pooling_mode='mean'):
        super().__init__()
        self.device = device
        self.num_views = len(d_list)
        self.ablation_mode = ablation_mode.lower()
        self.diff_condition_mode = diff_condition_mode
        self.drop_condition_prob = drop_condition_prob
        self.pooling_mode = pooling_mode.lower()
        if self.pooling_mode not in {'cls', 'mean'}:
            raise ValueError(f"未知 pooling_mode: {pooling_mode}，可选 'cls' 或 'mean'")

        self.embedding_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d, d_model), nn.LayerNorm(d_model), nn.GELU(),
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
            ) for d in d_list
        ])

        mode = self.ablation_mode
        if mode == 'b':
            self.use_transformer = False; self.use_diffusion = False
        elif mode == 'b_c':
            self.use_transformer = True; self.use_diffusion = False
        elif mode == 'b_g':
            self.use_transformer = False; self.use_diffusion = True
        elif mode == 'full':
            self.use_transformer = True; self.use_diffusion = True
        else:
            raise ValueError(f"未知消融模式: {mode}")

        if self.use_transformer:
            self.view_emb = nn.Parameter(torch.randn(self.num_views, d_model))

            if self.pooling_mode == 'cls':
                self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
            else:
                self.register_parameter('cls_token', None)
            self.transformer_layers = nn.ModuleList([
                TransformerBlock(d_model, heads, dropout) for _ in range(n_layers)
            ])
        else:
            self.view_emb = None
            self.cls_token = None

        self.rec_heads = nn.ModuleList([nn.Linear(d_model, d) for d in d_list])
        proj_dim = 256
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.BatchNorm1d(d_model), nn.ReLU(inplace=True), nn.Linear(d_model, proj_dim)
        )

        self.cluster_layer = nn.Parameter(torch.Tensor(n_clusters, d_model))
        g = torch.Generator()
        g.manual_seed(2024)
        with torch.no_grad():
            self.cluster_layer.copy_(torch.randn(self.cluster_layer.shape, generator=g))
            self.cluster_layer.data *= math.sqrt(2.0 / (n_clusters + d_model))

        if self.use_diffusion:
            self.latent_reg = LatentDiffusionManager(d_model, device)
        else:
            self.latent_reg = None

    def forward(self, x_list, mask, mode='train', pretrain=False,
                diffusion_reduction='mean', loss_reduction='mean',
                use_normalized_condition=True, teacher_H=None,
                enable_diffusion=True,
                return_cluster_diffusion=False,
                cdc_t_min=0,
                cdc_t_max=None,
                cluster_margin_delta=0.1,
                diffusion_scope='all',
                diffusion_ambiguous_ratio=0.0):
        bs = x_list[0].shape[0]
        feats = [self.embedding_layers[i](x_list[i]) for i in range(self.num_views)]

        if not self.use_transformer:
            valid_mask = mask.float().unsqueeze(-1)
            stacked = torch.stack(feats, dim=1) * valid_mask
            sum_views = stacked.sum(dim=1)
            count_views = valid_mask.sum(dim=1).clamp(min=1)
            h_cls = sum_views / count_views
        else:

            x_stack = torch.stack(feats, dim=1) + self.view_emb.unsqueeze(0)
            view_pad_mask = (mask == 0)

            if self.pooling_mode == 'cls':

                x_in = torch.cat([self.cls_token.expand(bs, -1, -1), x_stack], dim=1)
                cls_pad_mask = torch.zeros(
                    bs, 1, dtype=torch.bool, device=mask.device
                )
                transformer_mask = torch.cat([cls_pad_mask, view_pad_mask], dim=1)
                h_seq = x_in
                for layer in self.transformer_layers:
                    h_seq = layer(h_seq, mask=transformer_mask)
                h_cls = h_seq[:, 0, :]
            else:

                h_seq = x_stack
                for layer in self.transformer_layers:
                    h_seq = layer(h_seq, mask=view_pad_mask)

                valid_mask = mask.to(dtype=h_seq.dtype).unsqueeze(-1)
                sum_views = (h_seq * valid_mask).sum(dim=1)
                count_views = valid_mask.sum(dim=1).clamp(min=1.0)
                h_cls = sum_views / count_views

        H_normalized = F.normalize(h_cls, p=2, dim=1)
        normalized_centers = F.normalize(self.cluster_layer, p=2, dim=1)
        sim = torch.matmul(H_normalized, normalized_centers.T)
        q = F.softmax(sim / 0.2, dim=1)

        if mode == 'infer': return H_normalized, q

        if diffusion_reduction == 'none':
            t_diff = torch.zeros(bs, device=self.device)
        else:
            t_diff = torch.tensor(0.0, device=self.device)
        t_cdc = torch.zeros(bs, device=self.device)
        t_cluster_margin = torch.zeros(bs, device=self.device)

        if self.latent_reg is not None and enable_diffusion:
            diffusion_scope = str(diffusion_scope).lower()
            if diffusion_scope not in {'all', 'reliable'}:
                raise ValueError(
                    f"未知 diffusion_scope={diffusion_scope}，可选 'all' 或 'reliable'"
                )

            if pretrain or diffusion_scope == 'all':
                diffusion_idx = torch.arange(bs, device=H_normalized.device)
            else:
                diffusion_idx, _, _, _, _, _, _ = (
                    compute_reliable_index_by_ambiguity(
                        q,
                        ambiguous_ratio=diffusion_ambiguous_ratio
                    )
                )

            if diffusion_idx.numel() > 0:
                scale_factor = math.sqrt(self.cluster_layer.shape[1])
                H_diff = H_normalized[diffusion_idx]
                q_diff = q[diffusion_idx]
                H_scaled = H_diff * scale_factor
                teacher_H_diff = (
                    teacher_H[diffusion_idx]
                    if teacher_H is not None
                    else None
                )

                if pretrain:
                    diff_subset = self.latent_reg.get_loss(
                        H_scaled,
                        condition=None,
                        reduction=diffusion_reduction
                    )
                    if diffusion_reduction == 'none':
                        t_diff[diffusion_idx] = diff_subset
                    else:
                        t_diff = diff_subset
                else:

                    centers_for_condition = (
                        normalized_centers if use_normalized_condition
                        else self.cluster_layer
                    )

                    if self.diff_condition_mode in {'top2_boundary', 'top2_boundary_detach'}:
                        cond = self.boundary_condition(
                            H_diff, q_diff, centers_for_condition
                        )
                        cond_scaled = cond * scale_factor
                        loss_condition_mode = 'center_grad'
                    elif self.diff_condition_mode in {
                        'teacher_student', 'teacher_student_detach', 'ts_detach'
                    }:
                        if teacher_H_diff is None:
                            raise ValueError(
                                "teacher_student 条件需要在 Stage 2 训练时传入 teacher_H=H_anchor[idx]"
                            )
                        cond = self.teacher_student_condition(
                            H_diff, teacher_H_diff
                        )
                        cond_scaled = cond * scale_factor
                        loss_condition_mode = 'center_grad'
                    elif self.diff_condition_mode in {
                        'teacher_student_cluster',
                        'teacher_student_cluster_detach',
                        'ts_cluster_detach'
                    }:
                        if teacher_H_diff is None:
                            raise ValueError(
                                "teacher_student_cluster 条件需要在 Stage 2 训练时传入 teacher_H=H_anchor[idx]"
                            )
                        cond = self.teacher_student_cluster_condition(
                            H_diff,
                            teacher_H_diff,
                            q_diff,
                            centers_for_condition
                        )
                        cond_scaled = cond * scale_factor
                        loss_condition_mode = 'center_grad'
                    else:

                        expected_centers = torch.matmul(
                            q_diff.detach(),
                            centers_for_condition.detach()
                        )
                        cond_scaled = expected_centers * scale_factor
                        loss_condition_mode = self.diff_condition_mode

                    if (
                        self.training
                        and self.drop_condition_prob > 0
                        and random.random() < self.drop_condition_prob
                    ):
                        cond_scaled = torch.zeros_like(cond_scaled)

                    if return_cluster_diffusion:
                        diff_subset, H0_pred_scaled = (
                            self.latent_reg.get_loss_and_denoised(
                                H_scaled,
                                condition=cond_scaled,
                                condition_mode=loss_condition_mode,
                                t_min=cdc_t_min,
                                t_max=cdc_t_max,
                            )
                        )

                        H0_pred = F.normalize(
                            H0_pred_scaled / scale_factor,
                            p=2,
                            dim=1
                        )
                        centers_for_cluster = normalized_centers.detach()
                        sim_denoised = torch.matmul(
                            H0_pred, centers_for_cluster.T
                        )
                        q_denoised = F.softmax(
                            sim_denoised / 0.2, dim=1
                        )
                        cdc_subset = js_divergence_per_sample(
                            q_diff.detach(), q_denoised
                        )

                        margin_subset = torch.zeros_like(diff_subset)
                        if q_diff.shape[1] >= 2:
                            top2_idx = torch.topk(
                                q_diff.detach(), k=2, dim=1
                            ).indices
                            pos_idx = top2_idx[:, 0]
                            neg_idx = top2_idx[:, 1]
                            pos_sim = sim_denoised.gather(
                                1, pos_idx.unsqueeze(1)
                            ).squeeze(1)
                            neg_sim = sim_denoised.gather(
                                1, neg_idx.unsqueeze(1)
                            ).squeeze(1)
                            margin_subset = F.relu(
                                cluster_margin_delta + neg_sim - pos_sim
                            )

                        t_diff[diffusion_idx] = diff_subset
                        t_cdc[diffusion_idx] = cdc_subset
                        t_cluster_margin[diffusion_idx] = margin_subset
                    else:
                        diff_subset = self.latent_reg.get_loss(
                            H_scaled,
                            condition=cond_scaled,
                            reduction=diffusion_reduction,
                            condition_mode=loss_condition_mode
                        )
                        if diffusion_reduction == 'none':
                            t_diff[diffusion_idx] = diff_subset
                        else:
                            t_diff = diff_subset

        if loss_reduction == 'none':
            t_rec = torch.zeros(bs, device=self.device)
            t_cont = torch.zeros(bs, device=self.device)
            rec_view_count = torch.zeros(bs, device=self.device)
            cont_view_count = torch.zeros(bs, device=self.device)
        else:
            t_rec = torch.tensor(0.0, device=self.device)
            t_cont = torch.tensor(0.0, device=self.device)

        z_H = self.proj_head(H_normalized)

        for i in range(self.num_views):
            valid = mask[:, i] == 1
            if not valid.any():
                continue

            if loss_reduction == 'none':
                rec_i = F.mse_loss(
                    self.rec_heads[i](H_normalized[valid]),
                    x_list[i][valid],
                    reduction='none'
                ).mean(dim=1)
                t_rec[valid] += rec_i
                rec_view_count[valid] += 1.0
            else:
                t_rec += F.mse_loss(
                    self.rec_heads[i](H_normalized[valid]),
                    x_list[i][valid]
                )

            if not self.use_transformer:
                v_feat = feats[i][valid]
            else:

                v_feat = x_stack[:, i, :][valid]

            z_v = self.proj_head(v_feat)

            if loss_reduction == 'none':
                cont_i = 0.5 * (
                    info_nce_loss_per_sample(z_v, z_H[valid].detach())
                    + info_nce_loss_per_sample(z_H[valid], z_v.detach())
                )
                t_cont[valid] += cont_i
                cont_view_count[valid] += 1.0
            else:
                t_cont += 0.5 * (
                    info_nce_loss(z_v, z_H[valid].detach())
                    + info_nce_loss(z_H[valid], z_v.detach())
                )

        if loss_reduction == 'none':
            t_rec = t_rec / rec_view_count.clamp(min=1.0)
            t_cont = t_cont / cont_view_count.clamp(min=1.0)

        if return_cluster_diffusion:
            return (
                t_diff,
                t_cdc,
                t_cluster_margin,
                t_rec,
                t_cont,
                q,
                H_normalized,
            )
        return t_diff, t_rec, t_cont, q, H_normalized

class IMVCDataset(Dataset):
    def __init__(self, x_list, labels, mask):
        self.x_list, self.labels, self.mask = x_list, labels, mask
    def __len__(self): return self.labels.shape[0]
    def __getitem__(self, idx):
        return {'views': [x[idx] for x in self.x_list], 'label': self.labels[idx], 'mask': self.mask[idx], 'idx': idx}

def load_data_robust(mat_path):
    if not os.path.exists(mat_path): return None, None, None
    try: data = sio.loadmat(mat_path)
    except: return None, None, None

    keys = [k for k in data.keys() if not k.startswith('__')]
    label_key = next((c for c in ['Y', 'gt', 'gnd', 'truth', 'label', 'labels', 'class', 'y'] if c in keys), None)
    if not label_key: label_key = next((k for k in keys if 'label' in k.lower() or 'gt' in k.lower()), None)

    labels = data[label_key]
    if getattr(labels, 'dtype', None) == np.object_:
        max_size = 0
        best_labels = labels
        for item in labels.flatten():
            try:
                arr = np.array(item)
                if arr.size > max_size: max_size = arr.size; best_labels = arr
            except: pass
        labels = best_labels

    labels = np.array(labels).squeeze()
    if labels.ndim > 1: labels = labels.flatten()
    try: labels_tensor = torch.from_numpy(labels.astype(np.int64)).long()
    except: labels_tensor = torch.tensor(labels, dtype=torch.long)

    num_samples = labels_tensor.shape[0]
    safe_keys = [k for k in keys if k != label_key and 'fold' not in k.lower() and 'mask' not in k.lower() and 'miss' not in k.lower()]

    cleaned_views = []
    cell_key = None
    exclude_cell_names = {'categories', 'cateset', 'feanames', 'lenSmp', 'label_names', 'class_names'}
    for k in safe_keys:
        if k in exclude_cell_names: continue
        if getattr(data[k], 'dtype', None) == np.object_ and 1 < data[k].size < 20: cell_key = k; break

    if cell_key:
        for i, v in enumerate(data[cell_key].flatten()):
            while getattr(v, 'dtype', None) == np.object_ and v.size == 1: v = v.flat[0]
            if hasattr(v, 'toarray'): v = v.toarray()
            v_arr = np.array(v, dtype=np.float32)
            if v_arr.ndim > 2:
                v_arr = np.squeeze(v_arr)
                if v_arr.ndim > 2:
                    if v_arr.shape[0] == num_samples: v_arr = v_arr.reshape(num_samples, -1)
                    elif v_arr.shape[-1] == num_samples: v_arr = np.moveaxis(v_arr, -1, 0).reshape(num_samples, -1)
            if v_arr.ndim == 1: v_arr = v_arr.reshape(-1, 1)
            if v_arr.ndim == 2:
                if v_arr.shape[0] == num_samples: pass
                elif v_arr.shape[1] == num_samples: v_arr = v_arr.T
            cleaned_views.append(v_arr)
    else:
        safe_keys = sorted(safe_keys)
        for k in safe_keys:
            v = data[k]
            while getattr(v, 'dtype', None) == np.object_ and v.size == 1: v = v.flat[0]
            try:
                if hasattr(v, 'toarray'): v = v.toarray()
                v_arr = np.array(v, dtype=np.float32)
                if v_arr.ndim > 2:
                    v_arr = np.squeeze(v_arr)
                    if v_arr.ndim > 2:
                        if v_arr.shape[0] == num_samples: v_arr = v_arr.reshape(num_samples, -1)
                        elif v_arr.shape[-1] == num_samples: v_arr = np.moveaxis(v_arr, -1, 0).reshape(num_samples, -1)
                if v_arr.ndim == 1: v_arr = v_arr.reshape(-1, 1)
                if v_arr.ndim == 2:
                    if v_arr.shape[0] == num_samples: pass
                    elif v_arr.shape[1] == num_samples and v_arr.shape[0] != num_samples: v_arr = v_arr.T
                if v_arr.shape[0] == num_samples: cleaned_views.append(v_arr)
            except: pass

    view_data_list = []
    d_list = []
    for view in cleaned_views:
        if np.isnan(view).any(): view = np.nan_to_num(view)
        view = StandardScaler().fit_transform(view)
        view_data_list.append(torch.from_numpy(view))
        d_list.append(view.shape[1])

    return view_data_list, labels_tensor, d_list

def validate_mask_2d(mask, num_samples, num_views,
                     dataset_name='dataset', fold_idx=None, strict=True):
    fold_name = f"Fold_{int(fold_idx) + 1}" if fold_idx is not None else "current fold"
    prefix = f"{dataset_name} / {fold_name}"

    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)

    errors = []
    warnings = []

    if mask.ndim != 2:
        errors.append(f"掩码必须为二维 [N, V]，当前 shape={tuple(mask.shape)}")
    else:
        if mask.shape[0] != int(num_samples):
            errors.append(
                f"样本数不匹配：mask N={mask.shape[0]}，data N={num_samples}"
            )
        if mask.shape[1] != int(num_views):
            errors.append(
                f"视图数不匹配：mask V={mask.shape[1]}，data V={num_views}"
            )

    if not torch.isfinite(mask).all():
        errors.append("掩码包含 NaN 或 Inf")

    unique_values = torch.unique(mask.detach().cpu())
    invalid_values = [
        float(v) for v in unique_values
        if not (torch.isclose(v, torch.tensor(0, dtype=v.dtype))
                or torch.isclose(v, torch.tensor(1, dtype=v.dtype)))
    ]
    if invalid_values:
        errors.append(f"掩码不是严格二值，异常取值={invalid_values[:10]}")

    if errors:
        message = "；".join(errors)
        if strict:
            raise RuntimeError(f"❌ 掩码检测失败 [{prefix}]：{message}")
        print(f"⚠️ 掩码检测异常 [{prefix}]：{message}")

    if mask.ndim != 2 or mask.shape != (int(num_samples), int(num_views)):
        return mask.float()

    mask_bin = (mask > 0.5).float()
    visible_per_sample = mask_bin.sum(dim=1)
    visible_per_view = mask_bin.sum(dim=0)

    all_missing = visible_per_sample == 0
    complete_samples = visible_per_sample == num_views
    single_visible = visible_per_sample == 1
    empty_views = visible_per_view == 0

    if all_missing.any():
        bad_idx = torch.nonzero(all_missing, as_tuple=False).view(-1)[:10].tolist()
        errors.append(
            f"存在 {int(all_missing.sum())} 个全视图缺失样本，示例索引={bad_idx}"
        )
    if empty_views.any():
        bad_views = torch.nonzero(empty_views, as_tuple=False).view(-1).tolist()
        errors.append(f"存在完全不可见的视图，视图索引={bad_views}")
    if complete_samples.all():
        warnings.append("该折所有样本均为完整视图，可能加载了全 1 回退掩码")

    if errors:
        message = "；".join(errors)
        if strict:
            raise RuntimeError(f"❌ 掩码检测失败 [{prefix}]：{message}")
        print(f"⚠️ 掩码检测异常 [{prefix}]：{message}")

    total_entries = mask_bin.numel()
    missing_entries = int((mask_bin == 0).sum().item())
    missing_ratio = missing_entries / max(total_entries, 1)

    print("\n" + "-" * 72)
    print(f"🔍 掩码静态检测 [{prefix}]")
    print(
        f"shape={tuple(mask_bin.shape)} | unique={unique_values.tolist()} | "
        f"overall_missing={missing_ratio:.2%}"
    )
    print(
        f"完整样本={int(complete_samples.sum())}/{num_samples} | "
        f"单可见视图样本={int(single_visible.sum())}/{num_samples} | "
        f"全缺失样本={int(all_missing.sum())}/{num_samples}"
    )
    for v in range(num_views):
        visible_count = int(visible_per_view[v].item())
        view_missing_ratio = 1.0 - visible_count / max(num_samples, 1)
        print(
            f"  View {v + 1}: visible={visible_count}/{num_samples}, "
            f"missing={view_missing_ratio:.2%}"
        )
    for warning in warnings:
        print(f"⚠️ {warning}")
    print("✅ 掩码形状、二值性和可见性检查完成。")
    print("-" * 72)

    return mask_bin.to(mask.device)

def detect_mask_leakage(model, x_list, mask, device,
                        dataset_name='dataset', fold_idx=None,
                        max_samples=256, atol=1e-6, rtol=1e-5,
                        strict=True):
    fold_name = f"Fold_{int(fold_idx) + 1}" if fold_idx is not None else "current fold"
    prefix = f"{dataset_name} / {fold_name}"

    mask_cpu = mask.detach().cpu()
    eligible = (mask_cpu == 0).any(dim=1) & (mask_cpu == 1).any(dim=1)
    eligible_idx = torch.nonzero(eligible, as_tuple=False).view(-1)

    if eligible_idx.numel() == 0:
        print(f"⚠️ 掩码泄漏检测跳过 [{prefix}]：没有同时包含可见和缺失视图的样本。")
        return {
            'passed': True,
            'num_tested': 0,
            'max_h_delta': 0.0,
            'max_q_delta': 0.0,
            'prediction_changes': 0,
        }

    selected = eligible_idx[:min(int(max_samples), eligible_idx.numel())]
    selected_device = selected.to(device)
    test_mask = mask.to(device).index_select(0, selected_device)
    test_views = [x.to(device).index_select(0, selected_device) for x in x_list]

    perturbed_views = []
    for view_idx, x in enumerate(test_views):
        x_perturbed = x.clone()
        missing_rows = test_mask[:, view_idx] == 0
        if missing_rows.any():

            replacement = 100.0 + 10.0 * (view_idx + 1)
            x_perturbed[missing_rows] = replacement
        perturbed_views.append(x_perturbed)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        h_base, q_base = model(test_views, test_mask, mode='infer')
        h_changed, q_changed = model(perturbed_views, test_mask, mode='infer')
    if was_training:
        model.train()

    h_abs_delta = (h_base - h_changed).abs()
    q_abs_delta = (q_base - q_changed).abs()
    max_h_delta = float(h_abs_delta.max().item())
    mean_h_delta = float(h_abs_delta.mean().item())
    max_q_delta = float(q_abs_delta.max().item())
    mean_q_delta = float(q_abs_delta.mean().item())
    prediction_changes = int(
        (q_base.argmax(dim=1) != q_changed.argmax(dim=1)).sum().item()
    )

    h_pass = torch.allclose(h_base, h_changed, atol=atol, rtol=rtol)
    q_pass = torch.allclose(q_base, q_changed, atol=atol, rtol=rtol)
    passed = bool(h_pass and q_pass and prediction_changes == 0)

    print("\n" + "-" * 72)
    print(f"🧪 掩码动态泄漏检测 [{prefix}] | tested={selected.numel()}")
    print(
        f"H: max_delta={max_h_delta:.3e}, mean_delta={mean_h_delta:.3e} | "
        f"Q: max_delta={max_q_delta:.3e}, mean_delta={mean_q_delta:.3e}"
    )
    print(f"聚类预测变化数={prediction_changes}/{selected.numel()}")
    if passed:
        print("✅ 检测通过：扰动缺失视图不会改变 H 或 Q，掩码未发生信息泄漏。")
    else:
        print("❌ 检测失败：缺失视图仍影响 H/Q，请检查 attention mask 或 pooling。")
    print("-" * 72)

    if strict and not passed:
        raise RuntimeError(
            f"掩码动态泄漏检测失败 [{prefix}]："
            f"max_H_delta={max_h_delta:.3e}, max_Q_delta={max_q_delta:.3e}, "
            f"prediction_changes={prediction_changes}"
        )

    return {
        'passed': passed,
        'num_tested': int(selected.numel()),
        'max_h_delta': max_h_delta,
        'mean_h_delta': mean_h_delta,
        'max_q_delta': max_q_delta,
        'mean_q_delta': mean_q_delta,
        'prediction_changes': prediction_changes,
    }

def load_mask_robust(mask_path, num_samples, num_views, strict=False):
    fallback_mask = torch.ones(1, num_samples, num_views)

    def _mask_load_failure(reason):
        message = f"掩码加载失败: {reason} | path={mask_path}"
        if strict:
            raise RuntimeError(message)
        print(f"⚠️ {message}，将回退为全 1 掩码。")
        return fallback_mask

    if not os.path.exists(mask_path):
        return _mask_load_failure('文件不存在')
    try:
        data = sio.loadmat(mask_path)
    except Exception as exc:
        return _mask_load_failure(f'MAT 文件无法读取: {exc}')

    target_key = None
    for k in data.keys():
        if k.startswith('__'): continue
        if any(sub in k.lower() for sub in ['mask', 'miss', 'we', 'ind', 'w', 'fold']): target_key = k; break
    if target_key is None:
        for k in data.keys():
            if k.startswith('__'): continue
            try:
                if num_views in np.array(data[k]).shape: target_key = k; break
            except: pass
    if target_key is None:
        return _mask_load_failure('未找到候选掩码变量')

    mask = data[target_key]
    while mask.dtype == np.object_ and mask.size == 1: mask = mask.flat[0]
    try: mask = np.array(mask, dtype=np.float32)
    except: mask = np.array(mask.tolist(), dtype=np.float32)

    mask = np.squeeze(mask)
    if mask.ndim == 2:
        if mask.shape[1] != num_views and mask.shape[0] == num_views: mask = mask.T
        elif mask.shape[1] != num_views:
            return _mask_load_failure(
                f'二维掩码视图维不匹配: shape={mask.shape}, expected_views={num_views}'
            )
        mask = mask[np.newaxis, :, :]
    elif mask.ndim == 3:
        if mask.shape[2] != num_views:
            if mask.shape[1] == num_views: mask = np.transpose(mask, (0, 2, 1))
            else:
                return _mask_load_failure(
                    f'三维掩码视图维不匹配: shape={mask.shape}, expected_views={num_views}'
                )
    else:
        return _mask_load_failure(f'掩码维度非法: ndim={mask.ndim}, shape={mask.shape}')

    mask[mask > 0] = 1; mask[mask <= 0] = 0
    return torch.from_numpy(mask)

def run_experiment(ablation_mode, x_f, mask_f, labels_tensor, d_list, nc, device,
                   finetune=True, diff_in_ft=True, fold_idx=0,
                   custom_w_diff=None,
                   custom_w_pre_diff=0.1,
                   custom_w_ft_diff=None,
                   custom_w_cdc=0.0,
                   custom_w_margin=0.0,
                   cluster_margin_delta=0.1,
                   cdc_t_min=0,
                   cdc_t_max=None,
                   custom_d_model=768,
                   custom_n_layers=2,
                   custom_heads=4,
                   custom_dropout=0.2,
                   custom_pooling_mode='mean',
                   batch_size=128,
                   pretrain_epochs=500,
                   finetune_epochs=50,
                   update_interval=10,
                   kmeans_eval_interval=10,
                   diff_warmup_epochs=30,
                   diff_ramp_epochs=70,
                   ambiguous_ratio=0.0,
                   ambiguity_mode='cluster_hard',
                   dual_cluster_weight=0.5,
                   dual_missing_weight=0.5,
                   dual_gamma_cluster=2.0,
                   dual_gamma_missing=2.0,
                   missing_h_weight=0.5,
                   missing_q_weight=0.5,
                   diff_condition_mode='direction_detach',
                   use_normalized_condition=True,
                   drop_condition_prob=0.0,
                   freeze_denoiser_ft=False,
                   denoiser_ft_lr=1e-4,
                   base_ft_lr=1e-3,
                   rec_diff_only=False,
                   no_kl_anchor=False,
                   reevaluate_with_kmeans=True,
                   ds_name="dataset", tag="tag",
                   trace_dir=None,
                   stage1_checkpoint_path=None,
                   reuse_stage1_checkpoint=True,
                   force_retrain_stage1=False,
                   complete_diffusion_ablation=False,
                   stage2_kl_scope='reliable',
                   stage2_anchor_scope='reliable',
                   stage2_diffusion_scope='all',
                   stage2_seed=None,
                   enable_mask_detection=True,
                   strict_mask_detection=True,
                   mask_detection_max_samples=256,
                   seed=42):
    if enable_mask_detection:
        mask_f = validate_mask_2d(
            mask_f,
            num_samples=labels_tensor.shape[0],
            num_views=len(d_list),
            dataset_name=ds_name,
            fold_idx=fold_idx,
            strict=strict_mask_detection,
        )
    else:
        mask_f = (mask_f > 0.5).float()

    set_global_seed(seed)

    if custom_w_ft_diff is None:
        custom_w_ft_diff = custom_w_diff if custom_w_diff is not None else 0.2

    stage2_kl_scope = str(stage2_kl_scope).lower()
    stage2_anchor_scope = str(stage2_anchor_scope).lower()
    stage2_diffusion_scope = str(stage2_diffusion_scope).lower()
    ambiguity_mode = str(ambiguity_mode).lower()
    valid_ambiguity_modes = {
        'all', 'cluster_hard', 'missing_hard',
        'dual_hard', 'dual_weighted', 'dual_hybrid'
    }
    if ambiguity_mode not in valid_ambiguity_modes:
        raise ValueError(
            f"未知 ambiguity_mode={ambiguity_mode}，可选 {sorted(valid_ambiguity_modes)}"
        )

    for scope_name, scope_value in {
        'stage2_kl_scope': stage2_kl_scope,
        'stage2_anchor_scope': stage2_anchor_scope,
        'stage2_diffusion_scope': stage2_diffusion_scope,
    }.items():
        if scope_value not in {'all', 'reliable'}:
            raise ValueError(
                f"未知 {scope_name}={scope_value}，可选 'all' 或 'reliable'"
            )

    print(f"\n{'='*50}")
    print(f"🚀 数据集: {ds_name} | 模式: {tag} | 折号: {fold_idx+1}")
    print(
        f"配置: d_model={custom_d_model}, layers={custom_n_layers}, heads={custom_heads}, "
        f"dropout={custom_dropout}, pooling={custom_pooling_mode}, batch={batch_size}\n"
        f"扩散: λ_pre={custom_w_pre_diff}, λ_noise={custom_w_ft_diff}, "
        f"λ_cdc={custom_w_cdc}, λ_margin={custom_w_margin}, delta={cluster_margin_delta}, "
        f"t_sampling=Uniform[0,n_steps), diff_in_ft={diff_in_ft}, "
        f"freeze_denoiser_ft={freeze_denoiser_ft}, "
        f"kl_scope={stage2_kl_scope}, anchor_scope={stage2_anchor_scope}, "
        f"diffusion_scope={stage2_diffusion_scope}, "
        f"denoiser_ft_lr={denoiser_ft_lr}, base_ft_lr={base_ft_lr}\n"
        f"调度: warmup={diff_warmup_epochs}, ramp={diff_ramp_epochs}\n"
        f"模糊度路由: mode={ambiguity_mode}, hard_ratio={ambiguous_ratio}, "
        f"cluster_weight={dual_cluster_weight}, missing_weight={dual_missing_weight}, "
        f"gamma_cluster={dual_gamma_cluster}, gamma_missing={dual_gamma_missing}\n"
        f"损失范围: Rec/Info=all, KL=global-ambiguity-routed, "
        f"Anchor={stage2_anchor_scope}, Noise={stage2_diffusion_scope}\n"
        f"条件: condition_mode={diff_condition_mode}, "
        f"use_normalized_condition={use_normalized_condition}, "
        f"drop_condition_prob={drop_condition_prob}\n"
        f"机制: rec_diff_only={rec_diff_only}, no_kl_anchor={no_kl_anchor}, "
        f"reevaluate_with_kmeans={reevaluate_with_kmeans}"
    )
    print(f"{'='*50}")

    model = Stable_SOTA_Model(
        d_list,
        d_model=custom_d_model,
        n_layers=custom_n_layers,
        heads=custom_heads,
        dropout=custom_dropout,
        n_clusters=nc,
        device=device,
        ablation_mode=ablation_mode,
        diff_condition_mode=diff_condition_mode,
        drop_condition_prob=drop_condition_prob,
        pooling_mode=custom_pooling_mode
    ).to(device)

    if enable_mask_detection:
        detect_mask_leakage(
            model=model,
            x_list=x_f,
            mask=mask_f,
            device=device,
            dataset_name=ds_name,
            fold_idx=fold_idx,
            max_samples=mask_detection_max_samples,
            strict=strict_mask_detection,
        )

    if complete_diffusion_ablation:
        if model.use_diffusion or model.latent_reg is not None:
            raise AssertionError(
                "complete_diffusion_ablation=True 时必须使用 ablation_mode='b_c'，"
                "使 self.use_diffusion=False 且 self.latent_reg=None。"
            )
        nonzero_diff_weights = [
            float(custom_w_pre_diff),
            float(custom_w_ft_diff),
            float(custom_w_cdc),
            float(custom_w_margin),
        ]
        if any(abs(v) > 1e-12 for v in nonzero_diff_weights) or diff_in_ft:
            raise ValueError(
                "完整扩散消融要求 lambda_pre/lambda_ft/lambda_cdc/lambda_margin 全为 0，"
                "并设置 diff_in_ft=False。"
            )
        print("✅ 严格检查通过：当前模型完全不包含 latent diffusion/denoiser。")

    dataset = IMVCDataset(x_f, labels_tensor, mask_f)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    safe_tag = str(tag).replace('/', '_').replace(' ', '_')
    if trace_dir is not None:
        os.makedirs(trace_dir, exist_ok=True)
    pretrain_trace = []
    finetune_trace = []

    stage1_loaded_from_cache = False
    should_load_stage1 = (
        reuse_stage1_checkpoint
        and (not force_retrain_stage1)
        and stage1_checkpoint_path is not None
        and os.path.exists(stage1_checkpoint_path)
    )

    if should_load_stage1:
        print(f">>> 加载共享 Stage-1 checkpoint: {stage1_checkpoint_path}")
        try:
            payload = torch.load(
                stage1_checkpoint_path,
                map_location=device,
                weights_only=False,
            )
        except TypeError:

            payload = torch.load(stage1_checkpoint_path, map_location=device)

        state_dict = payload['model_state_dict'] if isinstance(payload, dict) and 'model_state_dict' in payload else payload
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Stage-1 checkpoint 与当前模型配置不兼容：{stage1_checkpoint_path}\n"
                "请删除旧 checkpoint，或设置 FORCE_REBUILD_STAGE1=True 后重新训练。"
            ) from exc
        stage1_loaded_from_cache = True
        print("✅ 已加载共享 Stage-1 参数，本实验不重复预训练。")
    else:
        print(">>> 预训练阶段开始...")
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)

        for ep in range(pretrain_epochs):
            ep_loss, ep_r, ep_c, ep_d = 0.0, 0.0, 0.0, 0.0
            for batch in loader:
                bx, bm = batch['views'], batch['mask']
                opt.zero_grad()
                use_stage1_diffusion = float(custom_w_pre_diff) > 0.0
                d, r, c, _, _ = model(
                    [x.to(device) for x in bx],
                    bm.to(device),
                    pretrain=True,
                    diffusion_reduction='mean',
                    enable_diffusion=use_stage1_diffusion,
                )
                if use_stage1_diffusion:
                    loss = r + 0.5 * c + custom_w_pre_diff * d
                else:

                    loss = r + 0.5 * c
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

                ep_loss += loss.item()
                ep_r += r.item()
                ep_c += c.item()
                ep_d += d.item() if torch.is_tensor(d) else float(d)

            num_b = max(1, len(loader))
            pretrain_trace.append([
                ep,
                ep_loss / num_b,
                ep_r / num_b,
                ep_c / num_b,
                ep_d / num_b,
                custom_w_pre_diff,
            ])
            if ep % 50 == 0 or ep == pretrain_epochs - 1:
                print(f"🔄 Pretrain Epoch {ep:03d}/{pretrain_epochs} | "
                      f"Total Loss: {ep_loss/num_b:.4f} | Rec: {ep_r/num_b:.4f} | "
                      f"Cont: {ep_c/num_b:.4f} | Diff: {ep_d/num_b:.4f}")

        if stage1_checkpoint_path is not None:
            os.makedirs(os.path.dirname(stage1_checkpoint_path), exist_ok=True)
            cpu_state = {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    'model_state_dict': cpu_state,
                    'meta': {
                        'dataset': ds_name,
                        'fold': int(fold_idx),
                        'ablation_mode': str(ablation_mode),
                        'd_model': int(custom_d_model),
                        'n_layers': int(custom_n_layers),
                        'heads': int(custom_heads),
                        'dropout': float(custom_dropout),
                        'pooling_mode': str(custom_pooling_mode),
                        'pretrain_epochs': int(pretrain_epochs),
                        'lambda_pre': float(custom_w_pre_diff),
                        'seed': int(seed),
                    }
                },
                stage1_checkpoint_path,
            )
            print(f"💾 已保存共享 Stage-1 checkpoint: {stage1_checkpoint_path}")

        if trace_dir is not None:
            pretrain_csv = os.path.join(
                trace_dir,
                f"pretrain_trace_{ds_name}_{safe_tag}_fold_{fold_idx+1}.csv"
            )
            with open(pretrain_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'epoch', 'total_loss', 'rec_loss',
                    'contrast_loss', 'diff_loss', 'lambda_pre'
                ])
                writer.writerows(pretrain_trace)
            print(f"📄 预训练 loss 轨迹已保存: {pretrain_csv}")

    print(">>> KMeans 初始化聚类中心...")
    model.eval()
    with torch.no_grad():
        H_all, _ = model([x.to(device) for x in x_f], mask_f.to(device), mode='infer')
    km = KMeans(n_clusters=nc, n_init=10, random_state=0, init='k-means++').fit(H_all.cpu().numpy())
    model.cluster_layer.data = torch.tensor(km.cluster_centers_, dtype=model.cluster_layer.dtype, device=device)

    model.eval()
    with torch.no_grad():
        H_init, q_init = model([x.to(device) for x in x_f], mask_f.to(device), mode='infer')
        labels_np = labels_tensor.cpu().numpy()

        preds_init = km.labels_
        acc_init, nmi_init, pur_init, ari_init, sil_init = evaluate_metrics(
            labels_np,
            preds_init,
            H_init.cpu().numpy()
        )
        print(
            f"Stage1(KMeans-on-H) -> ACC:{acc_init*100:.2f}% "
            f"NMI:{nmi_init*100:.2f}% PUR:{pur_init*100:.2f}% ARI:{ari_init*100:.2f}%"
        )

    if not finetune:
        print(">>> 跳过微调，返回预训练中心特征。")
        return acc_init, nmi_init, pur_init, ari_init, sil_init

    print(">>> 微调阶段开始...")
    if stage2_seed is None:
        stage2_seed = int(seed) + 10000 + int(fold_idx)
    set_global_seed(stage2_seed)
    print(f"🔁 Stage-2 分支固定随机种子: {stage2_seed}")
    H_anchor = H_all.detach().clone()

    if freeze_denoiser_ft and model.latent_reg is not None:
        for p in model.latent_reg.parameters():
            p.requires_grad = False
        print("🔒 微调阶段已冻结 latent_reg/denoiser 参数，仅通过固定扩散先验约束 encoder。")

    diff_params, base_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'latent_reg' in name:
            diff_params.append(param)
        else:
            base_params.append(param)

    param_groups = [{'params': base_params, 'lr': base_ft_lr}]
    if len(diff_params) > 0:
        param_groups.append({'params': diff_params, 'lr': denoiser_ft_lr})
    opt = torch.optim.Adam(param_groups)

    total_ep = int(finetune_epochs)
    if total_ep <= 0:
        raise ValueError(f"finetune_epochs 必须大于 0，当前为 {finetune_epochs}")
    if kmeans_eval_interval is not None:
        kmeans_eval_interval = int(kmeans_eval_interval)
        if kmeans_eval_interval <= 0:
            kmeans_eval_interval = None

    P_all = None
    num_stage2_samples = labels_tensor.shape[0]
    missing_ambiguity_all = torch.zeros(num_stage2_samples, device=device)
    missing_h_all = torch.zeros_like(missing_ambiguity_all)
    missing_q_all = torch.zeros_like(missing_ambiguity_all)
    counterfactual_mask_all = mask_f.detach().clone()

    global_kl_weights_all = torch.ones(num_stage2_samples, device=device)
    global_reliable_mask_all = torch.ones(num_stage2_samples, device=device)
    global_cluster_ambiguity_all = torch.zeros(num_stage2_samples, device=device)
    global_dual_ambiguity_all = torch.zeros(num_stage2_samples, device=device)

    history_loss = []
    history_acc = []

    kmeans_epoch_trace = []

    teacher_condition_modes = {
        'teacher_student', 'teacher_student_detach', 'ts_detach',
        'teacher_student_cluster', 'teacher_student_cluster_detach', 'ts_cluster_detach'
    }
    use_teacher_condition = str(diff_condition_mode).lower() in teacher_condition_modes

    for ep in range(total_ep):

        progress = ep / float(max(total_ep - 1, 1))
        w_anchor = 0.5 * max(0.1, 1.0 - progress)
        w_kl = 0.15 * progress

        stage2_diff_active = (
            model.use_diffusion
            and diff_in_ft
            and (
                custom_w_ft_diff > 0
                or custom_w_cdc > 0
                or custom_w_margin > 0
            )
        )
        if not stage2_diff_active:
            ramp_ratio = 0.0
        elif ep < diff_warmup_epochs:
            ramp_ratio = 0.0
        elif diff_ramp_epochs <= 0:
            ramp_ratio = 1.0
        else:
            ramp_ratio = min(
                1.0,
                (ep - diff_warmup_epochs + 1) / diff_ramp_epochs
            )

        w_diff = custom_w_ft_diff * ramp_ratio
        w_cdc = custom_w_cdc * ramp_ratio
        w_margin = custom_w_margin * ramp_ratio

        if ep % update_interval == 0 or P_all is None:

            reliability_routing_needed = any(
                scope == 'reliable'
                for scope in (
                    stage2_kl_scope,
                    stage2_anchor_scope,
                    stage2_diffusion_scope,
                )
            )

            need_missing_ambiguity = (
                reliability_routing_needed
                and ambiguity_mode in {
                    'missing_hard', 'dual_hard',
                    'dual_weighted', 'dual_hybrid'
                }
            )

            model.eval()
            with torch.no_grad():
                H_eval_all, Q_all = model(
                    [x.to(device) for x in x_f],
                    mask_f.to(device),
                    mode='infer'
                )
                P_all = target_distribution(Q_all).detach()

                if need_missing_ambiguity:
                    (
                        missing_ambiguity_all,
                        missing_h_all,
                        missing_q_all,
                        counterfactual_mask_all,
                    ) = compute_missingness_ambiguity(
                        model=model,
                        x_f=x_f,
                        mask_f=mask_f.to(device),
                        base_H=H_eval_all,
                        base_Q=Q_all,
                        seed=int(stage2_seed) + 777,
                        h_weight=missing_h_weight,
                        q_weight=missing_q_weight,
                    )
                else:
                    missing_ambiguity_all.zero_()
                    missing_h_all.zero_()
                    missing_q_all.zero_()
                    counterfactual_mask_all = mask_f.detach().clone()

                global_routing = build_dual_source_kl_weights(
                    q=Q_all,
                    missing_ambiguity=missing_ambiguity_all,
                    mode=ambiguity_mode,
                    ambiguous_ratio=ambiguous_ratio,
                    cluster_weight=dual_cluster_weight,
                    missing_weight=dual_missing_weight,
                    gamma_cluster=dual_gamma_cluster,
                    gamma_missing=dual_gamma_missing,
                )
                global_kl_weights_all = global_routing['kl_weights'].detach()
                global_reliable_mask_all = global_routing['reliable_mask'].detach()
                global_cluster_ambiguity_all = global_routing[
                    'cluster_ambiguity'
                ].detach()
                global_dual_ambiguity_all = global_routing[
                    'dual_ambiguity'
                ].detach()

            model.train()
            global_reliable_ratio = global_reliable_mask_all.mean().item()
            global_ambiguous_count = int(
                (global_reliable_mask_all <= 0).sum().item()
            )
            if need_missing_ambiguity:
                print(
                    f"🧭 Ep {ep:03d} 全局双源路由更新 | "
                    f"Missing-H={missing_h_all.mean().item():.4f} | "
                    f"Missing-Q={missing_q_all.mean().item():.4f} | "
                    f"Missing-Amb={missing_ambiguity_all.mean().item():.4f} | "
                    f"GlobalReliable={global_reliable_ratio:.3f} | "
                    f"GlobalAmbiguous={global_ambiguous_count}/{num_stage2_samples}"
                )
            else:
                print(
                    f"🧭 Ep {ep:03d} 全局聚类路由更新 | "
                    f"mode={ambiguity_mode} | "
                    f"GlobalReliable={global_reliable_ratio:.3f} | "
                    f"GlobalAmbiguous={global_ambiguous_count}/{num_stage2_samples}"
                )

        epoch_loss_sum = 0.0
        epoch_r_sum = 0.0
        epoch_c_sum = 0.0
        epoch_kl_sum = 0.0
        epoch_anchor_sum = 0.0
        epoch_diff_sum = 0.0
        epoch_cdc_sum = 0.0
        epoch_margin_sum = 0.0
        epoch_conf_sum = 0.0
        epoch_cluster_amb_sum = 0.0
        epoch_missing_amb_sum = 0.0
        epoch_dual_amb_sum = 0.0
        epoch_kl_weight_sum = 0.0

        for batch in loader:
            bx, bm, idx = batch['views'], batch['mask'], batch['idx']
            idx_device = idx.to(device=device, dtype=torch.long)
            opt.zero_grad()
            teacher_H_batch = (
                H_anchor[idx_device] if use_teacher_condition else None
            )

            need_cluster_diffusion_outputs = (
                stage2_diff_active
                and (custom_w_cdc > 0 or custom_w_margin > 0)
            )

            model_outputs = model(
                [x.to(device) for x in bx],
                bm.to(device),
                pretrain=False,
                diffusion_reduction='none',
                loss_reduction='none',
                use_normalized_condition=use_normalized_condition,
                teacher_H=teacher_H_batch,
                enable_diffusion=stage2_diff_active,
                return_cluster_diffusion=need_cluster_diffusion_outputs,
                cdc_t_min=cdc_t_min,
                cdc_t_max=cdc_t_max,
                cluster_margin_delta=cluster_margin_delta,

                diffusion_scope='all',
                diffusion_ambiguous_ratio=0.0,
            )

            if need_cluster_diffusion_outputs:
                (
                    d_per_sample,
                    cdc_per_sample,
                    margin_per_sample,
                    r_per_sample,
                    c_per_sample,
                    q,
                    H_b,
                ) = model_outputs
            else:
                (
                    d_per_sample,
                    r_per_sample,
                    c_per_sample,
                    q,
                    H_b,
                ) = model_outputs
                cdc_per_sample = torch.zeros_like(d_per_sample)
                margin_per_sample = torch.zeros_like(d_per_sample)

            p_batch = P_all[idx_device]

            batch_global_reliable_mask = global_reliable_mask_all[idx_device]
            batch_global_kl_weights = global_kl_weights_all[idx_device]
            cluster_ambiguity_batch = global_cluster_ambiguity_all[idx_device]
            missing_ambiguity_batch = missing_ambiguity_all[idx_device]
            dual_ambiguity_batch = global_dual_ambiguity_all[idx_device]

            batch_reliable_idx = torch.nonzero(
                batch_global_reliable_mask > 0,
                as_tuple=False,
            ).view(-1)
            batch_ambiguous_idx = torch.nonzero(
                batch_global_reliable_mask <= 0,
                as_tuple=False,
            ).view(-1)

            if stage2_kl_scope == 'all':
                kl_sample_weights = torch.ones(q.shape[0], device=q.device)
            else:
                kl_sample_weights = batch_global_kl_weights

            H_anchor_batch = H_anchor[idx_device]

            r = r_per_sample.mean()
            c = c_per_sample.mean()

            if stage2_diff_active and stage2_diffusion_scope == 'reliable':
                if batch_reliable_idx.numel() > 0:
                    diff_loss = d_per_sample[batch_reliable_idx].mean()
                    cdc_loss = cdc_per_sample[batch_reliable_idx].mean()
                else:
                    diff_loss = torch.tensor(0.0, device=device)
                    cdc_loss = torch.tensor(0.0, device=device)
            else:
                diff_loss = d_per_sample.mean()
                cdc_loss = cdc_per_sample.mean()

            kl_loss = weighted_kl_divergence(
                p=p_batch,
                q=q,
                sample_weights=kl_sample_weights,
            )

            if stage2_anchor_scope == 'all':
                anchor_loss = F.mse_loss(
                    H_b,
                    H_anchor_batch,
                    reduction='mean'
                )
            elif batch_reliable_idx.numel() > 0:
                anchor_loss = F.mse_loss(
                    H_b[batch_reliable_idx],
                    H_anchor_batch[batch_reliable_idx],
                    reduction='mean'
                )
            else:
                anchor_loss = torch.tensor(0.0, device=device)

            if batch_reliable_idx.numel() > 0:
                margin_loss = margin_per_sample[batch_reliable_idx].mean()
            else:
                margin_loss = torch.tensor(0.0, device=device)

            reliable_mask = batch_global_reliable_mask
            reliable_idx = batch_reliable_idx
            ambiguous_idx = batch_ambiguous_idx
            confidence_mask = kl_sample_weights

            diffusion_cluster_term = (
                w_diff * diff_loss
                + w_cdc * cdc_loss
                + w_margin * margin_loss
            )

            if rec_diff_only:

                loss = r + diffusion_cluster_term
            elif no_kl_anchor:
                kl_loss = torch.zeros_like(kl_loss)
                anchor_loss = torch.zeros_like(anchor_loss)
                loss = r + 0.05 * c + diffusion_cluster_term
            else:
                loss = (
                    r
                    + 0.05 * c
                    + w_anchor * anchor_loss
                    + w_kl * kl_loss
                    + diffusion_cluster_term
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            epoch_loss_sum += loss.item()
            epoch_r_sum += r.item()
            epoch_c_sum += c.item() if torch.is_tensor(c) else float(c)
            epoch_kl_sum += kl_loss.item()
            epoch_anchor_sum += anchor_loss.item()
            epoch_diff_sum += diff_loss.item() if torch.is_tensor(diff_loss) else float(diff_loss)
            epoch_cdc_sum += cdc_loss.item() if torch.is_tensor(cdc_loss) else float(cdc_loss)
            epoch_margin_sum += margin_loss.item() if torch.is_tensor(margin_loss) else float(margin_loss)
            epoch_conf_sum += reliable_mask.mean().item()
            epoch_cluster_amb_sum += cluster_ambiguity_batch.mean().item()
            epoch_missing_amb_sum += missing_ambiguity_batch.mean().item()
            epoch_dual_amb_sum += dual_ambiguity_batch.mean().item()
            epoch_kl_weight_sum += kl_sample_weights.mean().item()
            if (not no_kl_anchor) and (not use_teacher_condition):
                with torch.no_grad():

                    if stage2_anchor_scope == 'all':
                        H_anchor[idx_device] = (
                            0.90 * H_anchor[idx_device]
                            + 0.10 * H_b.detach()
                        )
                    elif reliable_idx.numel() > 0:
                        global_sample_idx = idx_device[reliable_idx]
                        H_anchor[global_sample_idx] = (
                            0.90 * H_anchor[global_sample_idx]
                            + 0.10 * H_b[reliable_idx].detach()
                        )

        model.eval()
        with torch.no_grad():
            H_curr, q_curr = model(
                [x.to(device) for x in x_f],
                mask_f.to(device),
                mode='infer'
            )
            H_curr_np = H_curr.cpu().numpy()
            acc_curr = cluster_acc(
                labels_np,
                q_curr.cpu().numpy().argmax(1)
            )

        should_eval_kmeans = (
            kmeans_eval_interval is not None
            and (
                ep == 0
                or (ep + 1) % kmeans_eval_interval == 0
                or ep == total_ep - 1
            )
        )
        if should_eval_kmeans:
            km_epoch = KMeans(
                n_clusters=nc,
                n_init=10,
                random_state=0,
                init='k-means++'
            ).fit(H_curr_np)
            km_acc, km_nmi, km_pur, km_ari, km_sil = evaluate_metrics(
                labels_np,
                km_epoch.labels_,
                H_curr_np,
            )
            kmeans_epoch_trace.append([
                ep + 1,
                km_acc * 100.0,
                km_nmi * 100.0,
                km_pur * 100.0,
                km_sil,
            ])
            print(
                f"📌 Epoch {ep + 1:03d} KMeans-on-H | "
                f"ACC:{km_acc*100:.2f}% NMI:{km_nmi*100:.2f}% "
                f"PUR:{km_pur*100:.2f}% ARI:{km_ari*100:.2f}%"
            )
        model.train()

        num_b = max(1, len(loader))
        avg_total = epoch_loss_sum / num_b
        history_loss.append(avg_total)
        history_acc.append(acc_curr)
        finetune_trace.append([
            ep,
            avg_total,
            epoch_r_sum / num_b,
            epoch_c_sum / num_b,
            epoch_kl_sum / num_b,
            epoch_anchor_sum / num_b,
            epoch_diff_sum / num_b,
            epoch_cdc_sum / num_b,
            epoch_margin_sum / num_b,
            w_anchor,
            w_kl,
            w_diff,
            w_cdc,
            w_margin,
            epoch_conf_sum / num_b,
            epoch_cluster_amb_sum / num_b,
            epoch_missing_amb_sum / num_b,
            epoch_dual_amb_sum / num_b,
            epoch_kl_weight_sum / num_b,
            acc_curr * 100,
        ])

        log_interval = max(1, min(10, total_ep))
        if ep == 0 or (ep + 1) % log_interval == 0 or ep == total_ep - 1:
            print(
                f"🟢 Fine-tune Ep {ep + 1:03d}/{total_ep} | Loss:{avg_total:.4f} | "
                f"ACC:{acc_curr*100:.2f}% | w_noise:{w_diff:.5f} | "
                f"KLWeight:{epoch_kl_weight_sum/num_b:.3f} | "
                f"ClusterAmb:{epoch_cluster_amb_sum/num_b:.3f} | "
                f"MissingAmb:{epoch_missing_amb_sum/num_b:.3f}"
            )

    if trace_dir is not None:
        finetune_csv = os.path.join(trace_dir, f"finetune_trace_{ds_name}_{safe_tag}_fold_{fold_idx+1}.csv")
        with open(finetune_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'total_loss', 'rec_loss', 'contrast_loss', 'kl_loss',
                'anchor_loss', 'noise_loss', 'cdc_loss', 'margin_loss',
                'w_anchor', 'w_kl', 'w_noise', 'w_cdc', 'w_margin',
                'hard_reliable_ratio', 'cluster_ambiguity',
                'missing_ambiguity', 'dual_ambiguity',
                'mean_kl_sample_weight', 'acc_percent'
            ])
            writer.writerows(finetune_trace)
        print(f"📄 微调 loss 轨迹已保存: {finetune_csv}")

        if kmeans_epoch_trace:
            kmeans_trace_csv = os.path.join(
                trace_dir,
                f"kmeans_epoch_trace_{ds_name}_{safe_tag}_fold_{fold_idx+1}.csv"
            )
            with open(kmeans_trace_csv, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'epoch', 'kmeans_acc_percent', 'kmeans_nmi_percent',
                    'kmeans_pur_percent', 'silhouette'
                ])
                writer.writerows(kmeans_epoch_trace)
            print(f"📄 KMeans-on-H 诊断轨迹已保存: {kmeans_trace_csv}")

    model.eval()
    with torch.no_grad():
        H_final, q_final = model([x.to(device) for x in x_f], mask_f.to(device), mode='infer')
        labels_np = labels_tensor.cpu().numpy()
        H_final_np = H_final.cpu().numpy()

        if reevaluate_with_kmeans or rec_diff_only:

            km_final = KMeans(n_clusters=nc, n_init=10, random_state=0, init='k-means++').fit(H_final_np)
            preds_final = km_final.labels_
            eval_note = "KMeans-on-H"
        else:
            preds_final = q_final.cpu().numpy().argmax(1)
            eval_note = "q-argmax"

        acc, nmi, pur, ari, sil = evaluate_metrics(labels_np, preds_final, H_final_np)
    print(f"✅ [{tag}] 最终折结果({eval_note}) -> ACC:{acc*100:.2f}% NMI:{nmi*100:.2f}% PUR:{pur*100:.2f}% ARI:{ari*100:.2f}%")

    if trace_dir is not None:
        stage_csv = os.path.join(trace_dir, f"stage_metrics_{ds_name}_{safe_tag}_fold_{fold_idx+1}.csv")
        with open(stage_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['stage', 'acc_percent', 'nmi_percent', 'pur_percent', 'silhouette', 'note'])
            writer.writerow(['stage1_before_finetune', f"{acc_init*100:.4f}", f"{nmi_init*100:.4f}", f"{pur_init*100:.4f}", f"{sil_init:.6f}", 'after pretraining and KMeans initialization'])
            writer.writerow(['stage2_after_finetune', f"{acc*100:.4f}", f"{nmi*100:.4f}", f"{pur*100:.4f}", f"{sil:.6f}", eval_note])
            writer.writerow(['delta_stage2_minus_stage1', f"{(acc-acc_init)*100:.4f}", f"{(nmi-nmi_init)*100:.4f}", f"{(pur-pur_init)*100:.4f}", f"{sil-sil_init:.6f}", 'positive means finetuning improves'])
        print(f"📄 Stage1/Stage2 对比已保存: {stage_csv}")

    _fig_root = os.path.dirname(trace_dir) if trace_dir is not None else './new-experiment_logs11'
    curve_dir = os.path.join(_fig_root, 'curves')
    tsne_dir = os.path.join(_fig_root, 'tsne')
    os.makedirs(curve_dir, exist_ok=True)
    os.makedirs(tsne_dir, exist_ok=True)

    try:
        safe_tag = str(tag).replace('/', '_').replace(' ', '_')
        unique_curve_name = f"curve_{ds_name}_{safe_tag}_fold_{fold_idx}.png"
        plot_dual_axis_curve(history_loss, history_acc, save_path=os.path.join(curve_dir, unique_curve_name))
    except Exception as e:
        print(f"⚠️ 曲线图保存失败: {e}")

    try:
        safe_tag = str(tag).replace('/', '_').replace(' ', '_')
        unique_tsne_name = f"tsne_{ds_name}_{safe_tag}_fold_{fold_idx}.png"
        plot_tsne(features=H_final_np,
                  labels=labels_np,
                  preds=preds_final,
                  save_path=os.path.join(tsne_dir, unique_tsne_name),
                  title=f"Ours ({tag})")
    except Exception as e:
        print(f"⚠️ t-SNE 散点图保存失败: {e}")

    return acc, nmi, pur, ari, sil

if __name__ == "__main__":
    set_global_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    TARGET_DATASET_NAMES = [
        'HW0.3', 'HW0.5', 'HW0.7',
        'FASHION0.1', 'FASHION0.3', 'FASHION0.5',
        'Scene0.1', 'Scene0.3', 'Scene0.5',
        'LAND0.1', 'LAND0.3', 'LAND0.5',
        'CALTECH0.1', 'CALTECH0.3', 'CALTECH0.5',
    ]
    REQUIRED_NUM_FOLDS = 10

    DEBUG_MODE = False
    DEBUG_NUM_FOLDS = 2

    FORMAL_PRETRAIN_EPOCHS = 500
    FORMAL_FINETUNE_EPOCHS = 100

    CUSTOM_D_MODEL = 768
    CUSTOM_N_LAYERS = 2
    CUSTOM_HEADS = 4
    CUSTOM_DROPOUT = 0.2
    CUSTOM_POOLING_MODE = 'cls'
    BATCH_SIZE = 128

    PRETRAIN_EPOCHS = FORMAL_PRETRAIN_EPOCHS
    FINETUNE_EPOCHS = FORMAL_FINETUNE_EPOCHS

    LAMBDA_PRE = 0.1

    LAMBDA_FT_COND = 0.2
    DENOISER_FT_LR = 1e-3
    BASE_FT_LR = 1e-3
    DROP_CONDITION_PROB = 0.0

    FORCE_REBUILD_STAGE1 = False

    datasets_config = [

        {
            'name': 'HW0.3',
            'mat_path': "data/HW/handwritten-5view.mat",
            'mask_path': "data/HW/HW--multiview_missing0.3.mat"
        },
        {
            'name': 'HW0.5',
            'mat_path': "data/HW/handwritten-5view.mat",
            'mask_path': "data/HW/handwritten-5view_percentDel_0.5.mat"
        },
        {
            'name': 'HW0.7',
            'mat_path': "data/HW/handwritten-5view.mat",
            'mask_path': "data/HW/HW--multiview_missing0.7.mat"
        },

        {
            'name': 'FASHION0.1',
            'mat_path': "data/FASHION/Fashion.mat",
            'mask_path': "data/FASHION/Fashion_percentDel_0.1.mat"
        },
        {
            'name': 'FASHION0.3',
            'mat_path': "data/FASHION/Fashion.mat",
            'mask_path': "data/FASHION/Fashion_percentDel_0.3.mat"
        },
        {
            'name': 'FASHION0.5',
            'mat_path': "data/FASHION/Fashion.mat",
            'mask_path': "data/FASHION/Fashion_percentDel_0.5.mat"
        },

        {
            'name': 'Scene0.1',
            'mat_path': "data/Scene/Scene15.mat",
            'mask_path': "data/Scene/Scene--multiview_missing0.1.mat"
        },
        {
            'name': 'Scene0.3',
            'mat_path': "data/Scene/Scene15.mat",
            'mask_path': "data/Scene/Scene--multiview_missing0.3.mat"
        },
        {
            'name': 'Scene0.5',
            'mat_path': "data/Scene/Scene15.mat",
            'mask_path': "data/Scene/SCENE15--multiview_missing0.5.mat"
        },

        {
            'name': 'LAND0.1',
            'mat_path': "data/LAND/LandUse-21.mat",
            'mask_path': "data/LAND/LAND--multiview_missing0.1.mat"
        },
        {
            'name': 'LAND0.3',
            'mat_path': "data/LAND/LandUse-21.mat",
            'mask_path': "data/LAND/LAND--multiview_missing0.3.mat"
        },
        {
            'name': 'LAND0.5',
            'mat_path': "data/LAND/LandUse-21.mat",
            'mask_path': "data/LAND/landuse--multiview_missing0.5.mat"
        },

        {
            'name': 'CALTECH0.1',
            'mat_path': "data/CALTECH/Caltech101-7.mat",
            'mask_path': "data/CALTECH/cal1--multiview_missing0.1.mat"
        },
        {
            'name': 'CALTECH0.3',
            'mat_path': "data/CALTECH/Caltech101-7.mat",
            'mask_path': "data/CALTECH/cal--multiview_missing0.3.mat"
        },
        {
            'name': 'CALTECH0.5',
            'mat_path': "data/CALTECH/Caltech101-7.mat",
            'mask_path': "data/CALTECH/Caltech101-7-multiview_missing0.5.mat"
        },
    ]

    FULL_MODEL = {
        'tag': 'full',
        'display_name': 'Full: Boundary-Reliable KL + Boundary-Reliable Diffusion',
        'ablation_mode': 'full',
        'stage1_family': 'shared_stage1_with_uncond_diff',
        'finetune': True,
        'lambda_pre': LAMBDA_PRE,
        'lambda_ft': LAMBDA_FT_COND,
        'ambiguity_mode': 'cluster_hard',
        'ambiguous_ratio': 0.1,
        'cluster_weight': 1.0,
        'missing_weight': 0.0,
        'gamma_cluster': 2.0,
        'gamma_missing': 2.0,
        'diff_in_ft': True,
        'freeze_denoiser_ft': False,
        'no_kl_anchor': False,
        'complete_diffusion_ablation': False,
        'kl_scope': 'reliable',
        'anchor_scope': 'reliable',
        'diffusion_scope': 'reliable',
        'unique_change': 'Full model with reliable-sample KL, anchoring, and diffusion',
    }
    exp = FULL_MODEL

    global_summary_rows = []

    for target_dataset_name in TARGET_DATASET_NAMES:
        target_ds = next(
            (d for d in datasets_config if d['name'] == target_dataset_name),
            None,
        )
        if target_ds is None:
            raise ValueError(f"未找到数据集配置: {target_dataset_name}")

        log_root = f'./AE_10fold_boundary_reliable_KL_{target_dataset_name}'
        trace_dir = os.path.join(log_root, 'loss_traces')
        checkpoint_dir = os.path.join(log_root, 'stage1_checkpoints')
        os.makedirs(log_root, exist_ok=True)
        os.makedirs(trace_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        summary_csv_path = os.path.join(
            log_root, f"summary_{target_dataset_name}.csv"
        )
        detailed_csv_path = os.path.join(
            log_root, f"detailed_10fold_{target_dataset_name}.csv"
        )
        config_csv_path = os.path.join(
            log_root, f"experiment_configs_{target_dataset_name}.csv"
        )

        with open(summary_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Dataset', 'ID', 'Method/Tag', 'Display Name',
                'ACC Mean±Std', 'NMI Mean±Std', 'PUR Mean±Std', 'ARI Mean±Std',
            ])

        with open(detailed_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Dataset', 'ID', 'Method/Tag', 'Fold',
                'ACC (%)', 'NMI (%)', 'PUR (%)', 'ARI (%)',
            ])

        with open(config_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'ID', 'tag', 'display_name', 'unique_change',
                'stage1_family', 'lambda_pre', 'lambda_ft',
                'kl_scope', 'kl_reliable_rule', 'ambiguity_mode', 'ambiguous_ratio',
                'cluster_weight', 'missing_weight',
                'anchor_scope', 'diff_in_ft', 'diffusion_scope',
                'diffusion_reliable_rule', 'pretrain_epochs',
                'finetune_epochs', 'd_model', 'n_layers', 'heads',
                'dropout', 'pooling', 'batch_size', 'base_ft_lr',
                'denoiser_ft_lr', 'num_folds',
            ])
            writer.writerow([
                exp['tag'].split('_', 1)[0],
                exp['tag'],
                exp['display_name'],
                exp['unique_change'],
                exp['stage1_family'],
                exp['lambda_pre'],
                exp['lambda_ft'],
                exp['kl_scope'],
                (
                    'cluster_boundary_hard_top10_percent'
                    if exp['kl_scope'] == 'reliable'
                    else 'all_samples'
                ),
                exp['ambiguity_mode'],
                exp['ambiguous_ratio'],
                exp['cluster_weight'],
                exp['missing_weight'],
                exp['anchor_scope'],
                exp['diff_in_ft'],
                exp['diffusion_scope'],
                (
                    'cluster_boundary_hard_top10_percent'
                    if exp['diffusion_scope'] == 'reliable'
                    else 'all_samples'
                ),
                PRETRAIN_EPOCHS,
                FINETUNE_EPOCHS,
                CUSTOM_D_MODEL,
                CUSTOM_N_LAYERS,
                CUSTOM_HEADS,
                CUSTOM_DROPOUT,
                CUSTOM_POOLING_MODE,
                BATCH_SIZE,
                BASE_FT_LR,
                DENOISER_FT_LR,
                REQUIRED_NUM_FOLDS,
            ])

        x_f, labels_tensor, d_list = load_data_robust(target_ds['mat_path'])
        if x_f is None:
            raise RuntimeError(
                f"数据集 {target_dataset_name} 加载失败，请检查 mat_path。"
            )

        nc = len(torch.unique(labels_tensor))
        mask_f_all = load_mask_robust(
            target_ds['mask_path'],
            labels_tensor.shape[0],
            len(d_list),
            strict=True,
        )

        if mask_f_all.shape[0] < REQUIRED_NUM_FOLDS:
            raise RuntimeError(
                f"数据集 {target_dataset_name} 的掩码仅包含 "
                f"{mask_f_all.shape[0]} 折，正式实验要求至少 "
                f"{REQUIRED_NUM_FOLDS} 折。"
            )

        fold_indices = list(range(REQUIRED_NUM_FOLDS))
        if DEBUG_MODE:
            fold_indices = fold_indices[:DEBUG_NUM_FOLDS]
        num_folds = len(fold_indices)

        print("\n" + "=" * 88)
        print(
            f"FULL MODEL 实验启动: {target_dataset_name} | "
            f"完整掩码折数={num_folds}"
        )
        print(
            f"样本数={labels_tensor.shape[0]} | 视图数={len(d_list)} | "
            f"类别数={nc} | folds={[i + 1 for i in fold_indices]}"
        )
        print(
            "每个缺失掩码使用对应的 Stage-1 checkpoint；"
            "KL、Anchor 和 Stage-II Diffusion 均使用基于聚类歧义度筛选的可靠样本。"
        )
        print("=" * 88)

        exp_id = exp['tag'].split('_', 1)[0]
        tag = exp['tag']
        log_file = os.path.join(
            log_root, f"{target_dataset_name}_{tag}.log"
        )
        tee = Tee(log_file)
        sys.stdout = tee

        try:
            print("\n" + "#" * 88)
            print(
                f">>> 启动实验 {exp_id}: {target_dataset_name} -> "
                f"{exp['display_name']}"
            )
            print(f">>> 唯一变化: {exp['unique_change']}")
            print("#" * 88)

            metric_records = {'acc': [], 'nmi': [], 'pur': [], 'ari': []}

            for fold_order, fold_idx in enumerate(fold_indices, start=1):
                print(
                    f"\n>>> 运行 {fold_order}/{num_folds} | "
                    f"Mask Fold_{fold_idx + 1}"
                )
                current_mask_2d = mask_f_all[fold_idx].clone().to(device)

                checkpoint_signature = (
                    f"{target_dataset_name}_fold{fold_idx + 1}_"
                    f"{exp['stage1_family']}_d{CUSTOM_D_MODEL}_"
                    f"l{CUSTOM_N_LAYERS}_h{CUSTOM_HEADS}_"
                    f"pool{CUSTOM_POOLING_MODE}_prew{LAMBDA_PRE}_"
                    f"ep{PRETRAIN_EPOCHS}_seed42.pt"
                )
                stage1_checkpoint_path = os.path.join(
                    checkpoint_dir,
                    checkpoint_signature,
                )

                force_retrain_this_run = (
                    FORCE_REBUILD_STAGE1
                )

                acc, nmi, pur, ari, _ = run_experiment(
                    exp['ablation_mode'],
                    x_f,
                    current_mask_2d,
                    labels_tensor,
                    d_list,
                    nc,
                    device,
                    finetune=exp['finetune'],
                    diff_in_ft=exp['diff_in_ft'],
                    fold_idx=fold_idx,
                    custom_w_pre_diff=exp['lambda_pre'],
                    custom_w_ft_diff=exp['lambda_ft'],
                    custom_w_cdc=0.0,
                    custom_w_margin=0.0,
                    cluster_margin_delta=0.1,
                    cdc_t_min=0,
                    cdc_t_max=None,
                    custom_d_model=CUSTOM_D_MODEL,
                    custom_n_layers=CUSTOM_N_LAYERS,
                    custom_heads=CUSTOM_HEADS,
                    custom_dropout=CUSTOM_DROPOUT,
                    custom_pooling_mode=CUSTOM_POOLING_MODE,
                    batch_size=BATCH_SIZE,
                    pretrain_epochs=PRETRAIN_EPOCHS,
                    finetune_epochs=FINETUNE_EPOCHS,
                    update_interval=10,
                    kmeans_eval_interval=10,
                    diff_warmup_epochs=0,
                    diff_ramp_epochs=0,
                    ambiguous_ratio=exp['ambiguous_ratio'],
                    ambiguity_mode=exp['ambiguity_mode'],
                    dual_cluster_weight=exp['cluster_weight'],
                    dual_missing_weight=exp['missing_weight'],
                    dual_gamma_cluster=exp['gamma_cluster'],
                    dual_gamma_missing=exp['gamma_missing'],
                    missing_h_weight=0.5,
                    missing_q_weight=0.5,
                    diff_condition_mode='direction_detach',
                    use_normalized_condition=True,
                    drop_condition_prob=DROP_CONDITION_PROB,
                    freeze_denoiser_ft=exp['freeze_denoiser_ft'],
                    denoiser_ft_lr=DENOISER_FT_LR,
                    base_ft_lr=BASE_FT_LR,
                    rec_diff_only=False,
                    no_kl_anchor=exp['no_kl_anchor'],
                    reevaluate_with_kmeans=True,
                    ds_name=target_dataset_name,
                    tag=tag,
                    trace_dir=trace_dir,
                    stage1_checkpoint_path=stage1_checkpoint_path,
                    reuse_stage1_checkpoint=True,
                    force_retrain_stage1=force_retrain_this_run,
                    complete_diffusion_ablation=exp[
                        'complete_diffusion_ablation'
                    ],
                    stage2_kl_scope=exp['kl_scope'],
                    stage2_anchor_scope=exp['anchor_scope'],
                    stage2_diffusion_scope=exp['diffusion_scope'],

                    stage2_seed=42000 + fold_idx,
                    enable_mask_detection=True,
                    strict_mask_detection=True,
                    mask_detection_max_samples=256,
                    seed=42,
                )

                acc_pct = acc * 100.0
                nmi_pct = nmi * 100.0
                pur_pct = pur * 100.0
                ari_pct = ari * 100.0
                metric_records['acc'].append(acc_pct)
                metric_records['nmi'].append(nmi_pct)
                metric_records['pur'].append(pur_pct)
                metric_records['ari'].append(ari_pct)

                with open(
                    detailed_csv_path,
                    'a',
                    newline='',
                    encoding='utf-8-sig',
                ) as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        target_dataset_name,
                        exp_id,
                        tag,
                        f"Fold_{fold_idx + 1}",
                        f"{acc_pct:.4f}",
                        f"{nmi_pct:.4f}",
                        f"{pur_pct:.4f}",
                        f"{ari_pct:.4f}",
                    ])

            mean_acc = float(np.mean(metric_records['acc']))
            std_acc = float(np.std(metric_records['acc']))
            mean_nmi = float(np.mean(metric_records['nmi']))
            std_nmi = float(np.std(metric_records['nmi']))
            mean_pur = float(np.mean(metric_records['pur']))
            std_pur = float(np.std(metric_records['pur']))
            mean_ari = float(np.mean(metric_records['ari']))
            std_ari = float(np.std(metric_records['ari']))

            acc_str = f"{mean_acc:.2f} ± {std_acc:.2f}"
            nmi_str = f"{mean_nmi:.2f} ± {std_nmi:.2f}"
            pur_str = f"{mean_pur:.2f} ± {std_pur:.2f}"
            ari_str = f"{mean_ari:.2f} ± {std_ari:.2f}"

            print("\n" + "🌟" * 25)
            print(
                f"🏆 {target_dataset_name} [{exp_id}] "
                f"10-fold 结果: {exp['display_name']}"
            )
            print(f"ACC: {acc_str}")
            print(f"NMI: {nmi_str}")
            print(f"PUR: {pur_str}")
            print(f"ARI: {ari_str}")
            print("🌟" * 25)

            with open(
                summary_csv_path,
                'a',
                newline='',
                encoding='utf-8-sig',
            ) as f:
                writer = csv.writer(f)
                writer.writerow([
                    target_dataset_name,
                    exp_id,
                    tag,
                    exp['display_name'],
                    acc_str,
                    nmi_str,
                    pur_str,
                    ari_str,
                ])

            global_summary_rows.append([
                target_dataset_name,
                exp_id,
                tag,
                exp['display_name'],
                acc_str,
                nmi_str,
                pur_str,
                ari_str,
            ])

        except Exception as exc:
            print(f"❌ 运行故障: {exc}")
            raise
        finally:
            sys.stdout = tee.terminal
            tee.close()

        print(f"\n✅ {target_dataset_name} 的 FULL MODEL 实验完成。")
        print(f"汇总结果: {summary_csv_path}")
        print(f"逐折结果: {detailed_csv_path}")
        print(f"共享 Stage-1 checkpoints: {checkpoint_dir}")

    combined_summary_path = './AE_10fold_boundary_reliable_KL_all_datasets.csv'
    with open(
        combined_summary_path,
        'w',
        newline='',
        encoding='utf-8-sig',
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            'Dataset', 'ID', 'Method/Tag', 'Display Name',
            'ACC Mean±Std', 'NMI Mean±Std', 'PUR Mean±Std', 'ARI Mean±Std',
        ])
        writer.writerows(global_summary_rows)

    print("\n" + "=" * 88)
    print("✅ 所有数据集的 FULL MODEL 实验全部完成。")
    print(f"所有数据集合并汇总: {combined_summary_path}")
    print("=" * 88)
