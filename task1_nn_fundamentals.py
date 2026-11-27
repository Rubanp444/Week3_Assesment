
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def relu(z): return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))   # subtract max for numerical stability
    return e / e.sum(axis=-1, keepdims=True)
def mse(y, p): return np.mean((np.asarray(y) - np.asarray(p)) ** 2)
def cross_entropy(y, p, eps=1e-12):
    """Binary cross-entropy (y in {0,1}, p = predicted probability)."""
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

print("softmax([2.0, 1.0, 0.1]) =", np.round(softmax([2.0, 1.0, 0.1]), 3))

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train(lr=0.5, epochs=5000, seed=1):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1, (2, 4)); b1 = np.zeros((1, 4))      # hidden: 4 ReLU units
    W2 = rng.normal(0, 1, (4, 1)); b2 = np.zeros((1, 1))      # output: 1 sigmoid unit
    losses = []
    for _ in range(epochs):
        
        z1 = X @ W1 + b1; a1 = relu(z1)
        z2 = a1 @ W2 + b2; a2 = sigmoid(z2)
        losses.append(cross_entropy(y, a2))
       
        n = X.shape[0]
        dz2 = (a2 - y) / n
        dW2 = a1.T @ dz2; db2 = dz2.sum(0, keepdims=True)
        dz1 = (dz2 @ W2.T) * (z1 > 0)                          # ReLU derivative
        dW1 = X.T @ dz1; db1 = dz1.sum(0, keepdims=True)
       
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    preds = sigmoid(relu(X @ W1 + b1) @ W2 + b2)
    return losses, preds

losses, preds = train(lr=0.5)
print("XOR predictions after training:", np.round(preds.ravel(), 2), "| final loss", round(losses[-1], 4))


w, x, b, t = 1.0, 2.0, 0.0, 10.0
print("By hand: dL/dw =", 2 * (w * x + b - t) * x, " dL/db =", 2 * (w * x + b - t))
try:
    import torch
    w_t = torch.tensor(1.0, requires_grad=True); b_t = torch.tensor(0.0, requires_grad=True)
    ((w_t * 2.0 + b_t - 10.0) ** 2).backward()
    print(f"Autograd: w.grad = {w_t.grad.item()}, b.grad = {b_t.grad.item()}")
except ImportError:
    print("PyTorch not installed - run `pip install torch` to see the autograd check")


plt.figure(figsize=(7, 4))
for lr, label in [(0.01, "lr=0.01 (too slow)"), (0.5, "lr=0.5 (good)"), (5, "lr=5 (unstable)")]:
    l, p = train(lr=lr)
    plt.plot(l, label=label)
    print(f"lr={lr}: final loss {l[-1]:.4f}, preds {np.round(p.ravel(), 2)}")
plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.title("XOR loss curves"); plt.legend(); plt.tight_layout()
plt.savefig("results/task1_loss_curves.png", dpi=150)
print("saved results/task1_loss_curves.png")

print("""
Dropout: randomly zeroes a fraction of activations during training so neurons can't co-adapt;
acts like averaging many thin networks and reduces overfitting. It is switched off at eval time.
BatchNorm: normalises each layer's inputs per mini-batch (then rescales with learnable gamma/beta).
Stabilises training, allows higher learning rates and has a mild regularising effect.
Early stopping: monitor validation loss/accuracy and stop when it hasn't improved for N epochs,
restoring the best weights. Prevents overfitting and saves compute.""")
