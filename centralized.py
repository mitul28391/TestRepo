import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.dataset import load_client_data
from src.model import LSTMAutoencoder

# -----------------------------
# CONFIGURATION
# -----------------------------
DATA_DIR = "data/processed"
FILES = ["house_1.csv", "house_2.csv", "house_3.csv"]

WINDOW_SIZE = 60          # Increased window size (stronger temporal modeling)
BATCH_SIZE = 32
EPOCHS = 15
LR = 0.001

MAX_SAMPLES = 200_000     # Subsampling to avoid trivial memorization

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = "results/plots"
os.makedirs(RESULTS_DIR, exist_ok=True)

# -----------------------------
# STEP 1: LOAD & MERGE DATA
# -----------------------------
all_sequences = []

for file in FILES:
    path = os.path.join(DATA_DIR, file)
    sequences = load_client_data(path, window=WINDOW_SIZE)
    all_sequences.append(sequences)

X = np.vstack(all_sequences)
print(f"Total sequences before subsampling: {X.shape[0]}")

# Subsample for stability and clarity
if X.shape[0] > MAX_SAMPLES:
    idx = np.random.choice(X.shape[0], MAX_SAMPLES, replace=False)
    X = X[idx]

print(f"Total centralized samples used: {X.shape[0]}")

X = torch.tensor(X, dtype=torch.float32)
dataset = TensorDataset(X)

# -----------------------------
# STEP 2: TRAIN / VALIDATION SPLIT
# -----------------------------
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# -----------------------------
# STEP 3: MODEL SETUP
# -----------------------------
model = LSTMAutoencoder(input_dim=1, hidden_dim=64).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# STEP 4: TRAINING LOOP
# -----------------------------
train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for (x,) in train_loader:
        x = x.to(DEVICE)

        optimizer.zero_grad()
        x_hat = model(x)
        loss = criterion(x_hat, x)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for (x,) in val_loader:
            x = x.to(DEVICE)
            x_hat = model(x)
            loss = criterion(x_hat, x)
            val_loss += loss.item()

    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6e} | Val Loss: {val_loss:.6e}"
    )

# -----------------------------
# STEP 5: SAVE MODEL
# -----------------------------
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/centralized_lstm_autoencoder.pth")

# -----------------------------
# STEP 6: LOSS CURVE PLOT
# -----------------------------
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Centralized LSTM Autoencoder Training")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "centralized_loss_curve.png"))
plt.show()

# -----------------------------
# STEP 7: RECONSTRUCTION ERROR
# -----------------------------
model.eval()
errors = []

with torch.no_grad():
    for (x,) in DataLoader(dataset, batch_size=BATCH_SIZE):
        x = x.to(DEVICE)
        x_hat = model(x)
        error = torch.mean((x - x_hat) ** 2, dim=(1, 2))
        errors.extend(error.cpu().numpy())

errors = np.array(errors)

mu = errors.mean()
sigma = errors.std()
threshold = mu + 3 * sigma

print(f"\nReconstruction Error Mean: {mu:.6e}")
print(f"Reconstruction Error Std : {sigma:.6e}")
print(f"Anomaly Threshold       : {threshold:.6e}")

# -----------------------------
# STEP 8: ERROR DISTRIBUTION
# -----------------------------
plt.figure()
plt.hist(errors, bins=50, alpha=0.75)
plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")
plt.title("Reconstruction Error Distribution (Centralized)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "centralized_error_distribution.png"))
plt.show()

# -----------------------------
# STEP 9: ANOMALY SCORE OVER TIME
# -----------------------------
plt.figure()
plt.plot(errors[:1000])
plt.axhline(threshold, color="red", linestyle="--", label="Threshold")
plt.xlabel("Sequence Index")
plt.ylabel("Reconstruction Error")
plt.title("Anomaly Score Over Time (Centralized)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "centralized_anomaly_timeline.png"))
plt.show()

print("\n✅ Centralized baseline completed successfully.")
