import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Generator(nn.Module):
    def __init__(self, noise_dim, condition_dim, output_dim=80):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim + condition_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, output_dim)
        )
        
    def forward(self, noise, condition, tau=1.0):
        # Shape: (Batch, 8, 10)
        logits = self.model(torch.cat((noise, condition), dim=1)).view(-1, 8, 10)
        
        if self.training:
            # Gumbel-Softmax allows backpropagation through discrete choices
            # Output stays (Batch, 8, 10) for the CNN Discriminator
            samples = F.gumbel_softmax(logits, tau=tau, hard=True)
            return samples, logits
        else:
            return F.softmax(logits, dim=-1)

class ConvDiscriminator(nn.Module):
    def __init__(self, num_classes=10, condition_dim=6, hidden_channels=128):
        super().__init__()
        
        # We concatenate the 10-digit one-hot vector with the condition vector
        in_channels = num_classes + condition_dim
        
        self.model = nn.Sequential(
            # Layer 1: Look at neighbors (kernel_size=3)
            spectral_norm(nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2),
            
            # Layer 2: Deeper features
            spectral_norm(nn.Conv1d(hidden_channels, hidden_channels * 2, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2),
            
            # Layer 3: Condense the sequence
            spectral_norm(nn.Conv1d(hidden_channels * 2, hidden_channels * 4, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2),
        )
        
        # Final layer: Flatten the sequence and output a single Real/Fake score
        self.fc = spectral_norm(nn.Linear(hidden_channels * 4 * 8, 1))

    def forward(self, date_probs, condition):
        # date_probs shape: (Batch, 8, 10). We need it to be (Batch, 10, 8) for Conv1d
        x = date_probs.permute(0, 2, 1) 
        
        # condition shape: (Batch, cond_dim). We need to stretch it across all 8 tokens
        # New shape: (Batch, cond_dim, 8)
        cond_expanded = condition.unsqueeze(-1).expand(-1, -1, 8)
        
        # Concatenate along the channel dimension
        h = torch.cat([x, cond_expanded], dim=1) # (Batch, 10 + cond_dim, 8)
        
        # Pass through CNN
        h = self.model(h)
        
        # Flatten and score
        h = h.view(h.size(0), -1)
        return self.fc(h)

def train_cgan():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train   = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'X.pt'), weights_only=True)
    y_train   = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'y_tokens.pt'), weights_only=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)

    noise_dim, condition_dim = 100, X_train.shape[1]
    
    generator     = Generator(noise_dim, condition_dim).to(device)
    # Instantiate the new Convolutional Discriminator
    discriminator = ConvDiscriminator(num_classes=10, condition_dim=condition_dim).to(device)

    optimizer_G = torch.optim.Adam(generator.parameters(),     lr=0.0001, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    ce_loss_fn = nn.CrossEntropyLoss()

    print("Training Convolutional cWGAN (Hybrid Anchor & Temperature Annealing)...")
    
    n_critic = 5 
    
    for epoch in range(200):
        total_d_loss = 0.0
        total_g_loss = 0.0
        
        # Anneal temperature from 1.0 down to a sharp 0.1 over the first 100 epochs
        current_tau = max(0.1, 1.0 - (epoch / 100.0))

        for batch_idx, (conditions, y_idx) in enumerate(train_loader):
            batch_size = conditions.size(0)
            conditions, y_idx = conditions.to(device), y_idx.to(device)
            
            # Create one-hot encoding for the real data. Shape becomes (Batch, 8, 10)
            real_one_hot = F.one_hot(y_idx, num_classes=10).float()

            # --- Train Discriminator (Critic) ---
            optimizer_D.zero_grad()
            
            # Grade the real data
            d_real = discriminator(real_one_hot, conditions)
            
            # Grade the fake data
            noise  = torch.randn(batch_size, noise_dim, device=device)
            fake_samples, _ = generator(noise, conditions, tau=current_tau) 
            d_fake = discriminator(fake_samples.detach(), conditions)
            
            # Wasserstein Loss
            d_loss = -torch.mean(d_real) + torch.mean(d_fake)
            d_loss.backward()
            optimizer_D.step()
            total_d_loss += d_loss.item()

            # --- Train Generator ---
            # Only update the generator once every n_critic steps
            if batch_idx % n_critic == 0:
                optimizer_G.zero_grad()
                
                noise = torch.randn(batch_size, noise_dim, device=device)
                fake_samples, fake_logits = generator(noise, conditions, tau=current_tau)
                g_fake = discriminator(fake_samples, conditions)

                # Pure Adversarial Loss
                adv_loss = -torch.mean(g_fake)
                
                # THE HYBRID FIX:
                # Apply supervised penalty ONLY to Month and Decade (tokens 0-4)
                # We do NOT penalize the day or the final year digit (tokens 5-7)
                logits_det = fake_logits[:, 0:5, :].permute(0, 2, 1)
                target_det = y_idx[:, 0:5]
                penalty_det = ce_loss_fn(logits_det, target_det)

                # Combine losses (Anchor weight of 2.0)
                g_loss = adv_loss + 2.0 * penalty_det 
                
                g_loss.backward()
                optimizer_G.step()
                total_g_loss += g_loss.item()

        if (epoch + 1) % 20 == 0:
            avg_d = total_d_loss / len(train_loader)
            avg_g = (total_g_loss * n_critic) / len(train_loader) # Scale back up for logging
            print(f"Epoch [{epoch+1}/200] | Tau: {current_tau:.2f} | D Loss: {avg_d:.4f} | G Loss: {avg_g:.4f}")

    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    torch.save(generator.state_dict(), os.path.join(BASE_DIR, 'models', 'cgan.pth'))
    print("Saved CGAN model to models/cgan.pth")

if __name__ == "__main__":
    train_cgan()    