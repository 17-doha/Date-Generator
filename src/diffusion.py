import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Constants ──────────────────────────────────────────────────────────────
MASK_TOKEN = 10        # 11th vocabulary item
VOCAB_SIZE  = 11       # digits 0-9 + MASK
SEQ_LEN     = 8
T_MAX       = 4.0      # e^{-4} ≈ 1.8% survival → effectively full masking


# ── Sinusoidal Timestep Embedding ──────────────────────────────────────────
class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half  = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


# ── Discrete Score Network ─────────────────────────────────────────────────
class DiscreteScoreNetwork(nn.Module):
    """
    Seq-to-Seq Transformer that outputs concrete scores s_θ(x_t, t)_y.

    From the lecture (slide 18):
        s_θ(x, t)_y  ≈  p_t(y) / p_t(x)    for y a neighbour of x

    Since tokens are perturbed independently, for position k:
        s_θ(x_t, t)_{y^k}  ≈  p_t(y^k | x_0^k) / p_t(x_t^k | x_0^k)

    Output: (B, SEQ_LEN, VOCAB_SIZE)  — positive values via Softplus
    """
    def __init__(self, seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, cond_dim=6,
                 t_dim=64, hidden_dim=256, nhead=8, num_layers=4, p_uncond=0.10):
        super().__init__()
        self.p_uncond    = p_uncond
        self.seq_len     = seq_len
        self.vocab_size  = vocab_size

        self.t_embed     = SinusoidalTimestepEmbedding(t_dim)

        # Embed discrete tokens (including MASK=10)
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed   = nn.Embedding(seq_len,    hidden_dim)

        # Project combined condition (timestep + tabular features)
        self.cond_proj   = nn.Linear(t_dim + cond_dim, hidden_dim)

        # Transformer — sees the full sequence at once (non-autoregressive)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            batch_first=True, dropout=0.0, norm_first=True   # Pre-LN is more stable
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm_out    = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        # x_t  : (B, L)  long  — tokens ∈ {0…9, 10=MASK}
        # t    : (B,)    float — continuous time ∈ [0, T_MAX]
        # cond : (B, C)  float — tabular conditioning vector
        B = x_t.shape[0]

        # Classifier-Free Guidance: drop condition with probability p_uncond
        if self.training and self.p_uncond > 0:
            drop = (torch.rand(B, 1, device=cond.device) > self.p_uncond).float()
            cond = cond * drop

        # Build condition vector
        t_emb    = self.t_embed(t)                                          # (B, t_dim)
        cond_vec = self.cond_proj(torch.cat([t_emb, cond], dim=-1))        # (B, D)

        # Token + position embeddings
        pos = torch.arange(self.seq_len, device=x_t.device)
        h   = self.token_embed(x_t) + self.pos_embed(pos).unsqueeze(0)    # (B, L, D)
        h   = h + cond_vec.unsqueeze(1)                                    # inject condition

        h = self.transformer(h)
        h = self.norm_out(h)

        # Softplus → scores are strictly positive (required for concrete scores)
        return F.softplus(self.output_proj(h))                             # (B, L, V)


# ── Forward Process: Absorbing (MASK) ──────────────────────────────────────
def absorbing_forward(x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Corrupt x0 with the absorbing/masking forward process.

    From the lecture (slide 33), the absorbing Q matrix gives:
        p(x_t^k = x_0^k  | x_0^k, t) = e^{-t}        (token survives)
        p(x_t^k = MASK   | x_0^k, t) = 1 - e^{-t}    (token is masked)

    x0 : (B, L)  long  ∈ {0…9}
    t  : (B,)    float ∈ [0, T_MAX]
    """
    alpha = torch.exp(-t).unsqueeze(-1)                          # (B, 1)
    should_mask = torch.rand(x0.shape, device=x0.device) > alpha
    x_t = x0.clone()
    x_t[should_mask] = MASK_TOKEN
    return x_t


# ── Score Entropy Loss ─────────────────────────────────────────────────────
def score_entropy_loss(scores: torch.Tensor, x_t: torch.Tensor,
                       x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Denoising Score Entropy loss (lecture slides 26-27).

    For MASKED positions  (x_t^k = MASK):
    ─────────────────────────────────────
    The concrete score target (from Bayesian posterior):
        s*(y) = p_t(y | x_0^k) / p_t(MASK | x_0^k)
              = e^{-t} / (1 - e^{-t})   if  y = x_0^k
              = 0                         otherwise

    DSE loss (lecture eq. on slide 27):
        L = Σ_y  s_y  −  ratio · log(s_{x_0^k})
        where ratio = e^{-t} / (1 - e^{-t})

    The Σ s_y term penalises mass on wrong tokens.
    The log s_{x_0} term rewards the correct token.
    → This is a principled form of weighted cross-entropy.

    For CLEAN positions  (x_t^k = x_0^k):
    ──────────────────────────────────────
    Forward rate Q_t(MASK, x) = 1 — the only neighbour is MASK.
        ratio = (1 - e^{-t}) / e^{-t}
        L = s[MASK]  −  ratio · log(s[MASK])

    scores : (B, L, V)   positive concrete scores (Softplus output)
    x_t    : (B, L)      noisy sequence (may contain MASK_TOKEN)
    x0     : (B, L)      clean target tokens ∈ {0…9}
    t      : (B,)        continuous time
    """
    B, L, V  = scores.shape
    alpha    = torch.exp(-t)          # (B,)  — e^{-t}
    loss     = torch.tensor(0.0, device=scores.device)
    n_terms  = 0

    for k in range(L):
        s_k   = scores[:, k, :]      # (B, V)
        xt_k  = x_t[:, k]            # (B,)
        x0_k  = x0[:, k]             # (B,)

        masked = (xt_k == MASK_TOKEN)
        clean  = ~masked

        # ── Masked positions ─────────────────────────────────────────────
        if masked.any():
            a_m      = alpha[masked]                              # (n,)
            ratio_m  = a_m / (1.0 - a_m + 1e-8)                 # e^{-t}/(1-e^{-t})

            s_m      = s_k[masked]                                # (n, V)
            x0_m     = x0_k[masked]                              # (n,)  ∈ {0…9}
            idx      = torch.arange(len(x0_m), device=scores.device)

            s_correct = s_m[idx, x0_m]                           # score at true token
            # DSE: Σ_y s_y  −  ratio · log(s_{x_0})
            loss_m   = s_m.sum(dim=-1) - ratio_m * torch.log(s_correct + 1e-8)
            loss    += loss_m.mean()
            n_terms += 1

        # ── Clean positions ───────────────────────────────────────────────
        if clean.any():
            a_c      = alpha[clean]                               # (n,)
            ratio_c  = (1.0 - a_c) / (a_c + 1e-8)               # (1-e^{-t})/e^{-t}

            s_c      = s_k[clean]                                 # (n, V)
            s_mask   = s_c[:, MASK_TOKEN]                        # score at MASK token

            # DSE: s[MASK]  −  ratio · log(s[MASK])
            loss_c   = s_mask - ratio_c * torch.log(s_mask + 1e-8)
            loss    += loss_c.mean()
            n_terms += 1

    return loss / max(n_terms, 1)


# ── Training ──────────────────────────────────────────────────────────────
def train_diffusion():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'X.pt'), weights_only=True)
    y_train = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'y_tokens.pt'), weights_only=True)
    # y_train: (N, 8) long — raw integer tokens ∈ {0…9}, NO SCALING NEEDED

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)

    model     = DiscreteScoreNetwork(cond_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    print("Training Discrete Diffusion (Absorbing/MASK + Score Entropy)...")
    for epoch in range(200):
        total = 0.0
        for cond, x0 in loader:
            cond, x0 = cond.to(device), x0.to(device)          # x0 is long tensor

            # Sample continuous time t ∈ [0, T_MAX]
            t    = torch.rand(x0.shape[0], device=device) * T_MAX

            # Corrupt: tokens → possibly MASK
            x_t  = absorbing_forward(x0, t)                    # (B, 8) long

            # Predict concrete scores
            scores = model(x_t, t, cond)                        # (B, 8, 11)

            # Score Entropy loss (not MSE, not cross-entropy — proper discrete diffusion)
            loss = score_entropy_loss(scores, x_t, x0, t)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()

        scheduler.step()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/200] | Loss: {total/len(loader):.4f}")

    torch.save(model.state_dict(), os.path.join(BASE_DIR, 'models', 'diffusion.pth'))
    print("Saved to models/diffusion.pth")


if __name__ == "__main__":
    train_diffusion()