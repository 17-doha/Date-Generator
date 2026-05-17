import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Encoder(nn.Module):
    def __init__(self, x_dim=80, cond_dim=6, latent_dim=32, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + cond_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),            nn.SiLU(),
        )
        self.fc_mu     = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

    def forward(self, x, cond):
        h = self.net(torch.cat([x, cond], dim=-1))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 2)

class RNNDecoder(nn.Module):
    def __init__(self, cond_dim=6, latent_dim=32, hidden_dim=256, emb_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(11, emb_dim) # 10 digits + SOS
        
        # Map [z, condition] to initial hidden state
        self.init_h0 = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim),
            nn.SiLU()
        )
        
        self.rnn = nn.RNN(
            input_size=emb_dim + cond_dim, 
            hidden_size=hidden_dim, 
            num_layers=2, 
            dropout=0.1, 
            nonlinearity='tanh', 
            batch_first=True
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 10)
        )

    def _step(self, token_input, cond, h):
        emb = self.embedding(token_input)
        cond_expanded = cond.unsqueeze(1)
        rnn_in = torch.cat([emb, cond_expanded], dim=-1)
        
        out, h = self.rnn(rnn_in, h)
        
        fc_in = torch.cat([out.squeeze(1), cond], dim=-1)
        logits = self.fc(fc_in)
        return logits, h

    def forward(self, z, cond, y_targets=None):
        B = z.size(0)
        # Expand initial hidden state for 2 layers
        h_0 = self.init_h0(torch.cat([z, cond], dim=-1)).unsqueeze(0).expand(2, -1, -1).contiguous()
        
        if self.training and y_targets is not None:
            logits_list = []
            h = h_0
            sos = torch.full((B, 1), 10, dtype=torch.long, device=z.device)
            current_input = sos
            
            for t in range(8):
                logits, h = self._step(current_input, cond, h)
                logits_list.append(logits)
                current_input = y_targets[:, t].unsqueeze(1)
                
            return torch.stack(logits_list, dim=1) # (B, 8, 10)
        else:
            tokens = []
            current_token = torch.full((B, 1), 10, dtype=torch.long, device=z.device)
            h = h_0
            for _ in range(8):
                logits, h = self._step(current_token, cond, h)
                pred = logits.argmax(dim=-1)
                tokens.append(pred)
                current_token = pred.unsqueeze(1)
            return torch.stack(tokens, dim=1) # (B, 8)

class CVAE(nn.Module):
    def __init__(self, x_dim=80, cond_dim=6, latent_dim=32):
        super().__init__()
        self.encoder = Encoder(x_dim, cond_dim, latent_dim)
        self.decoder = RNNDecoder(cond_dim, latent_dim)

    def forward(self, x_idx, cond):
        # One-hot encode inputs for encoder
        x_one_hot = F.one_hot(x_idx, num_classes=10).float().view(x_idx.size(0), -1)
        mu, logvar = self.encoder(x_one_hot, cond)
        std = torch.exp(0.5 * logvar)
        z   = mu + std * torch.randn_like(std)
        # Pass targets for Teacher Forcing during training
        logits = self.decoder(z, cond, x_idx)
        return logits, mu, logvar

def train_cvae():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train   = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'X.pt'), weights_only=True)
    y_train   = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'y_tokens.pt'), weights_only=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)
    model        = CVAE(cond_dim=X_train.shape[1]).to(device)
    optimizer    = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    criterion_recon = nn.CrossEntropyLoss(reduction='sum')

    print("Training CVAE (Autoregressive RNN Decoder)...")
    for epoch in range(200):
        total_loss = total_recon = total_kl = 0.0

        for cond, y_idx in train_loader:
            cond, y_idx = cond.to(device), y_idx.to(device)
            
            recon_logits, mu, logvar = model(y_idx, cond)

            recon_logits = recon_logits.permute(0, 2, 1)
            recon_loss = criterion_recon(recon_logits, y_idx) / y_idx.size(0)

            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / y_idx.size(0)

            # Increase KL weight slightly so latent space structures better
            loss = recon_loss + 0.1 * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss    += loss.item()
            total_recon   += recon_loss.item()
            total_kl      += kl_loss.item()

        scheduler.step()
        if (epoch + 1) % 20 == 0:
            n = len(train_loader)
            print(f"Epoch [{epoch+1}/200] | Loss: {total_loss/n:.4f} | "
                  f"Recon: {total_recon/n:.4f} | KL: {total_kl/n:.4f}")

    torch.save(model.state_dict(), os.path.join(BASE_DIR, 'models', 'cvae.pth'))
    print("Saved CVAE model to models/cvae.pth")

if __name__ == "__main__":
    train_cvae()