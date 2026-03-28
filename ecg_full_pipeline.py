import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wfdb
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc

# ---------------- CONFIG ---------------- #

FILES = ["00001_lr", "00002_lr", "00003_lr", "00004_lr", "00005_lr"]
EPOCHS = 15
LR = 0.001

# ---------------- DOWNLOAD DATA ---------------- #

def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        os.system(f"wget {url}")

print("Downloading dataset...")

base_url = "https://physionet.org/files/ptb-xl/1.0.1/records100/00000/"

for f in FILES:
    download_file(base_url + f + ".dat", f + ".dat")
    download_file(base_url + f + ".hea", f + ".hea")

# ---------------- LOAD DATA ---------------- #

def load_signals(files):
    signals = []
    for f in files:
        record = wfdb.rdrecord(f)
        signals.append(record.p_signal[:, 0])
    return np.array(signals)

print("\nLoading ECG signals...")
X = load_signals(FILES)

# Dummy labels (replace later with real labels)
y = np.ones(len(X))

print("Data shape:", X.shape)

# ---------------- TRAIN TEST SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train).float().unsqueeze(1)
X_test = torch.tensor(X_test).float().unsqueeze(1)

y_train = torch.tensor(y_train).float()
y_test = torch.tensor(y_test).float()

# ---------------- MODEL ---------------- #

class ECGModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(1, 32, 5)
        self.pool = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, 5)

        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.attn = nn.Linear(64, 1)

        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.permute(0, 2, 1)

        x = self.transformer(x)

        weights = torch.softmax(self.attn(x), dim=1)
        x = torch.sum(weights * x, dim=1)

        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))

        return x

model = ECGModel()

# ---------------- TRAINING ---------------- #

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

print("\nTraining started...\n")

for epoch in range(EPOCHS):
    outputs = model(X_train)
    loss = criterion(outputs.squeeze(), y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {loss.item():.4f}")

# ---------------- EVALUATION ---------------- #

print("\nEvaluating model...\n")

with torch.no_grad():
    preds = model(X_test)

preds = preds.numpy().flatten()
pred_labels = (preds > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, pred_labels))
print("Precision:", precision_score(y_test, pred_labels))
print("Recall:", recall_score(y_test, pred_labels))
print("F1 Score:", f1_score(y_test, pred_labels))

# ---------------- ROC CURVE ---------------- #

fpr, tpr, _ = roc_curve(y_test, preds)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ---------------- SAVE MODEL ---------------- #

os.makedirs("ecg_model", exist_ok=True)
torch.save(model.state_dict(), "ecg_model/ecg_model.pt")

print("\n✅ Model saved in ecg_model/ecg_model.pt")