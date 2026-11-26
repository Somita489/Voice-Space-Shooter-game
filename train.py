import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split
from model import CNN
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


from mfcc import *

# ---------------------------------------------------------
# 1. Download Dataset from Google Drive via gdown
# ---------------------------------------------------------
# !pip install -q gdown
# import gdown

# GDRIVE_FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID_HERE"
ZIP_PATH = "/kaggle/input/target_speech_data.zip"
EXTRACT_DIR = "/kaggle/input/target_speech_data"

OUTPUT_DIR = "/kaggle/input/datasets/somitaagarwal/voicedata/target_speech_data"
MODEL_SAVE_PATH = "/kaggle/working/model_new.pth"
sample_rate=16000

# ---------------------------------------------------------
# 2. Setup Device (Kaggle GPU)
# ---------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

TARGET_SR = sample_rate
TARGET_LENGTH = sample_rate

label_map = {
    "left": 0,
    "right": 1,
    "go": 2,
    "unknown": 3
}

X = []
y = []

# ---------------------------------------------------------
# 3. Process Audio & Extract MFCCs
# ---------------------------------------------------------
for label in label_map:
    folder = os.path.join(OUTPUT_DIR, label)
    if not os.path.exists(folder):
        print(f"Warning: Directory {folder} missing")
        continue

    for filename in os.listdir(folder):
        if not filename.endswith(".wav"):
            continue

        filepath = os.path.join(folder, filename)
        audio, sr = sf.read(filepath)

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        if sr != TARGET_SR:
            audio = resample_poly(audio, TARGET_SR, sr)
            sr = TARGET_SR

        if len(audio) > TARGET_LENGTH:
            audio = audio[:TARGET_LENGTH]
        elif len(audio) < TARGET_LENGTH:
            audio = np.pad(audio, (0, TARGET_LENGTH - len(audio)))

        mfcc = extract_mfcc(audio)

        # Check whether MFCC extraction was successful
        if mfcc is None:
            print("MFCC extraction failed:", filepath)
            continue

        if mfcc.shape == (13, 98):
            mfcc = mfcc.T

        if mfcc.shape != (98, 13):
            continue

        X.append(mfcc)
        y.append(label_map[label])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

# ---------------------------------------------------------
# 4. Train / Val / Test Split
# ---------------------------------------------------------
torch.manual_seed(42)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)

        if self.features.ndim == 2:
            self.features = self.features.reshape(-1, 98, 13)

        self.features = self.features.unsqueeze(1)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


train_dataset = CustomDataset(X_train, y_train)
val_dataset = CustomDataset(X_val, y_val)
test_dataset = CustomDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, pin_memory=True)



model = CNN(input_channels=1, num_classes=len(label_map)).to(device)

learning_rate = 0.001
epochs = 50

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

# ---------------------------------------------------------
# 6. Training Loop
# ---------------------------------------------------------
for epoch in range(epochs):
    model.train()
    total_epoch_loss = 0.0

    for batch_features, batch_labels in train_loader:
        batch_features = batch_features.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(batch_features)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()

        total_epoch_loss += loss.item()

    avg_loss = total_epoch_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_features, batch_labels in val_loader:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

# ---------------------------------------------------------
# 7. Evaluation & Save Weights
# ---------------------------------------------------------
def evaluate(model, loader):
    model.eval()
    total = 0
    correct = 0

    with torch.no_grad():
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            outputs = model(batch_features)
            _, predicted = torch.max(outputs, 1)

            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

    return correct / total if total > 0 else 0.0


print("Train Accuracy:", evaluate(model, train_loader))
print("Val Accuracy:", evaluate(model, val_loader))
print("Test Accuracy:", evaluate(model, test_loader))

# Save to Kaggle working directory
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Model saved to {MODEL_SAVE_PATH}")

