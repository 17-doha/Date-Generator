import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class AutoregressiveDatePredictor(nn.Module):
    def __init__(self, cond_dim, hidden_dim=256, emb_dim=32):
        super().__init__()
        # 10 digits (0-9) + 1 SOS token (index 10)
        self.embedding = nn.Embedding(11, emb_dim)
        
        # Map condition to initial hidden state
        self.cond_to_h0 = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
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
        
    def _run_step(self, token_input, condition, h):
        emb = self.embedding(token_input) # (B, 1, emb_dim)
        # Re-inject condition into RNN input
        cond_expanded = condition.unsqueeze(1) # (B, 1, cond_dim)
        rnn_in = torch.cat([emb, cond_expanded], dim=-1) # (B, 1, emb_dim + cond_dim)
        
        out, h = self.rnn(rnn_in, h) # out: (B, 1, hidden_dim)
        
        # Re-inject condition into classifier
        fc_in = torch.cat([out.squeeze(1), condition], dim=-1) # (B, hidden_dim + cond_dim)
        logits = self.fc(fc_in) # (B, 10)
        return logits, h

    def forward(self, condition, y_targets=None):
        B = condition.size(0)
        # Expand initial hidden state for 2 layers
        h_0 = self.cond_to_h0(condition).unsqueeze(0).expand(2, -1, -1).contiguous()
        
        if self.training and y_targets is not None:
            # Teacher Forcing step-by-step
            logits_list = []
            h = h_0
            sos = torch.full((B, 1), 10, dtype=torch.long, device=condition.device)
            current_input = sos
            
            for t in range(8):
                logits, h = self.run_step(current_input, condition, h)
                logits_list.append(logits)
                current_input = y_targets[:, t].unsqueeze(1) # Next step's input is ground truth
                
            return torch.stack(logits_list, dim=1) # (B, 8, 10)
        else:
            # Autoregressive generation
            tokens = []
            current_token = torch.full((B, 1), 10, dtype=torch.long, device=condition.device)
            h = h_0
            for _ in range(8):
                logits, h = self.run_step(current_token, condition, h)
                pred = logits.argmax(dim=-1)        # (B,)
                tokens.append(pred)
                current_token = pred.unsqueeze(1)
            return torch.stack(tokens, dim=1)       # (B, 8)

    def run_step(self, token_input, condition, h):
        # Expose internal step
        return self._run_step(token_input, condition, h)

def train_predictor():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'X.pt'), weights_only=True)
    y_train = torch.load(os.path.join(BASE_DIR, 'data', 'train', 'y_tokens_rnn.pt'), weights_only=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)
    model = AutoregressiveDatePredictor(cond_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    criterion = nn.CrossEntropyLoss(reduction='none')

    print("Training Autoregressive Date Predictor (RNN)...")
    
    # Weights: m1, m2, y1, y2, y3 (1.0) -> y4, d1, d2 (3.0)
    token_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0], device=device)

    for epoch in range(200):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            logits = model(X_batch, y_batch) # (B, 8, 10)
            
            # Loss shape (B, 8)
            raw_loss = criterion(logits.transpose(1, 2), y_batch)
            weighted_loss = (raw_loss * token_weights).mean()

            optimizer.zero_grad()
            weighted_loss.backward()
            optimizer.step()
            total_loss += weighted_loss.item()

        scheduler.step()

        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/200] | Loss: {total_loss/len(train_loader):.4f}")

    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(BASE_DIR, 'models', 'date_predictor.pth'))
    print("Saved Date Predictor to models/date_predictor.pth")

if __name__ == "__main__":
    train_predictor()