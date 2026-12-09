import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import sys
sys.stdout.reconfigure(encoding='utf-8')


# ===============================
#  LOAD & CLEAN DATA (Excel File)
# ===============================

file_path = "Hyderabad_AQI_Date_CO_NO2_SO2.xlsx"

data = pd.read_excel(file_path)

# Keep only required columns (modify if needed)
data = data[['CO', 'NO2', 'SO2']]

# Remove commas if present
data = data.replace(',', '', regex=True)

# Convert to numeric
data = data.apply(pd.to_numeric, errors='coerce')

# Drop missing values
data = data.dropna()

# Remove unrealistic values
data = data[(data['SO2'] > 0) & (data['SO2'] < 500)]
data = data[(data['NO2'] > 0) & (data['NO2'] < 500)]
data = data[(data['CO'] > 0)]

print("Final Clean Shape:", data.shape)


# ===============================
#  CREATE LABELS
# ===============================

y = np.where(
    (data['NO2'] > 90) |
    (data['SO2'] > 180),
    1, 0
)

print("Class distribution:", np.bincount(y))


# ===============================
#  NORMALIZE
# ===============================

X = data[['CO', 'NO2', 'SO2']].values

scaler = MinMaxScaler()
X = scaler.fit_transform(X)


# ===============================
#  TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

X_train = torch.FloatTensor(X_train)
X_test  = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test  = torch.LongTensor(y_test)


# ===============================
#  SPIKE ENCODING
# ===============================

num_steps = 45

def rate_encoding(x):
    rand = torch.rand((num_steps, x.size(0), x.size(1)))
    return (rand < x).float()


# ===============================
#  DEFINE SNN MODEL
# ===============================

beta = 0.9

class PollutionSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1     = nn.Linear(3, 48)
        self.dropout = nn.Dropout(p=0.2)
        self.lif1    = snn.Leaky(beta=beta)
        self.fc2     = nn.Linear(48, 2)
        self.lif2    = snn.Leaky(beta=beta)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk2_rec = []

        for step in range(num_steps):
            cur1 = self.fc1(x[step])
            cur1 = self.dropout(cur1)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk2_rec.append(spk2)

        return torch.stack(spk2_rec)


# ===============================
#  TRAIN MODEL
# ===============================

model = PollutionSNN()

class_counts = np.bincount(y_train.numpy())
weights = torch.FloatTensor(class_counts.sum() / (len(class_counts) * class_counts))

loss_fn   = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)

num_epochs = 150

for epoch in range(num_epochs):
    spike_data  = rate_encoding(X_train)
    output      = model(spike_data)
    output_sum  = output.sum(dim=0)
    loss        = loss_fn(output_sum, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 15 == 0:
        print("Epoch:", epoch, "Loss:", loss.item())


# ===============================
#  TEST ACCURACY
# ===============================

with torch.no_grad():
    spike_test  = rate_encoding(X_test)
    output      = model(spike_test)
    output_sum  = output.sum(dim=0)
    _, predicted = torch.max(output_sum, 1)
    accuracy    = (predicted == y_test).float().mean()

print("🔥 Test Accuracy:", accuracy.item())


# ===============================
#  CLASSIFICATION REPORT
#  Shows per-class Precision,
#  Recall and F1 — this tells us
#  if Polluted is actually learned
# ===============================

print("\n── Classification Report ──")
print(classification_report(
    y_test.numpy(),
    predicted.numpy(),
    target_names=["Clean (0)", "Polluted (1)"]
))

print("── Confusion Matrix ──")
cm = confusion_matrix(y_test.numpy(), predicted.numpy())
print(cm)
print("  [TN  FP]")
print("  [FN  TP]")
print(f"\n  TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")
print(f"  Clean    correctly predicted : {cm[0,0]}/{cm[0,0]+cm[0,1]}")
print(f"  Polluted correctly predicted : {cm[1,1]}/{cm[1,0]+cm[1,1]}")


# ===============================
#  EXPORT FPGA WEIGHTS
# ===============================

w1 = model.fc1.weight.data.numpy()
w2 = model.fc2.weight.data.numpy()

scale = 128
w1_q = (w1 * scale).round().astype(int)
w2_q = (w2 * scale).round().astype(int)

np.savetxt("fc1_quantized.csv", w1_q, fmt="%d", delimiter=",")
np.savetxt("fc2_quantized.csv", w2_q, fmt="%d", delimiter=",")

print("\nFPGA weights saved successfully!")