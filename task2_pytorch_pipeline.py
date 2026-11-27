
import copy, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

torch.manual_seed(42); np.random.seed(42)

data = load_breast_cancer()
X_tr, X_val, y_tr, y_val = train_test_split(data.data, data.target, test_size=0.2,
                                            stratify=data.target, random_state=42)
scaler = StandardScaler().fit(X_tr)            # fit on train only -> no leakage
X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)

class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

train_dl = DataLoader(CsvDataset(X_tr, y_tr), batch_size=32, shuffle=True)
val_dl = DataLoader(CsvDataset(X_val, y_val), batch_size=32, shuffle=False)

class MLP(nn.Module):
    def __init__(self, n_in=30, h1=64, h2=32, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, h1), nn.BatchNorm1d(h1), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h2, 1))
    def forward(self, x): return self.net(x).squeeze(1)   # raw logits

def accuracy(model, dl):
    model.eval(); correct = n = 0
    with torch.no_grad():
        for xb, yb in dl:
            pred = (torch.sigmoid(model(xb)) > 0.5).float()
            correct += (pred == yb).sum().item(); n += len(yb)
    return correct / n

model = MLP()
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

best_acc, best_epoch, best_state, patience, bad = 0.0, 0, None, 8, 0
for epoch in range(1, 41):
    model.train(); total = 0
    for xb, yb in train_dl:
        opt.zero_grad()                 
        loss = loss_fn(model(xb), yb)    
        loss.backward()                  
        opt.step()                      
        total += loss.item() * len(yb)
    val_acc = accuracy(model, val_dl)
    print(f"epoch {epoch:02d} | train loss {total/len(train_dl.dataset):.4f} | val acc {val_acc:.4f}")
    if val_acc > best_acc:
        best_acc, best_epoch, best_state, bad = val_acc, epoch, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= patience:
            print(f"Early stopping at epoch {epoch}"); break

print(f"Best val accuracy {best_acc:.2f} at epoch {best_epoch}")


torch.save(best_state, "models/mlp_breast_cancer.pt")
model.load_state_dict(best_state)
orig_acc = accuracy(model, val_dl)
new_model = MLP(); new_model.load_state_dict(torch.load("models/mlp_breast_cancer.pt")); new_model.eval()
new_acc = accuracy(new_model, val_dl)
print(f"Reloaded model accuracy: {new_acc:.2f} ({'identical' if new_acc == orig_acc else 'DIFFERENT'})")


lr = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
print(f"sklearn LogisticRegression accuracy: {lr.score(X_val, y_val):.2f}")
