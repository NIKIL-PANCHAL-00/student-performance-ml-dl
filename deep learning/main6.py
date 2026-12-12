import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ==============================================================================
# DEEP LEARNING — MODULE 1: Neural Networks, Forward Pass & Backpropagation
# Dataset: StudentsPerformance.csv (1000 rows, 8 columns)
# ==============================================================================

# 1. Load Dataset & Problem Framing (Zero Target Leakage)
DATA_PATH = Path(__file__).resolve().parent.parent / "StudentsPerformance.csv"
df = pd.read_csv(DATA_PATH)
y_reg = df["math score"].values.astype(np.float32)
y_clf = (df["math score"] >= 80).astype(np.float32).values
X = df.drop(columns=["math score"])

num_cols = ["reading score", "writing score"]
nom_cols = ["gender", "race/ethnicity", "lunch", "test preparation course"]
ord_cols = ["parental level of education"]
edu_order = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

# 2. Train / Val / Test Split FIRST (Zero Data Leakage)
X_temp, X_test, y_temp_clf, y_test_clf, y_temp_reg, y_test_reg = train_test_split(
    X, y_clf, y_reg, test_size=0.20, random_state=42, stratify=y_clf
)
X_train, X_val, y_train_clf, y_val_clf, y_train_reg, y_val_reg = train_test_split(
    X_temp, y_temp_clf, y_temp_reg, test_size=0.20, random_state=42, stratify=y_temp_clf
)

# 3. Leak-Free Preprocessing -> PyTorch Float32 Tensors (14 features)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), nom_cols),
        ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ord", OrdinalEncoder(categories=[edu_order]))]), ord_cols),
    ]
)

X_train_np = preprocessor.fit_transform(X_train).astype(np.float32)
X_val_np = preprocessor.transform(X_val).astype(np.float32)
X_test_np = preprocessor.transform(X_test).astype(np.float32)

X_train_t = torch.from_numpy(X_train_np)
X_val_t = torch.from_numpy(X_val_np)
X_test_t = torch.from_numpy(X_test_np)

y_train_clf_t = torch.from_numpy(y_train_clf).unsqueeze(1)
y_val_clf_t = torch.from_numpy(y_val_clf).unsqueeze(1)
y_test_clf_t = torch.from_numpy(y_test_clf).unsqueeze(1)

y_train_reg_t = torch.from_numpy(y_train_reg).unsqueeze(1)
y_val_reg_t = torch.from_numpy(y_val_reg).unsqueeze(1)
y_test_reg_t = torch.from_numpy(y_test_reg).unsqueeze(1)

in_dim = X_train_t.shape[1]
print(f"PyTorch Tensors Ready -> Train: {tuple(X_train_t.shape)} | Val: {tuple(X_val_t.shape)} | Test: {tuple(X_test_t.shape)}")

# 4. Multi-Layer Perceptron (MLP) — Unregularized Baseline
#    (Overfit hota tha -> Module 2 & 3 me LayerNorm/Dropout/AdamW/CosineLR se upgrade ho chuka hai, isliye commented)
# print("\n" + "=" * 70)
# print("MODULE 1: PyTorch MLP + Forward Pass & Backpropagation")
# print("=" * 70)
# m1_model = nn.Sequential(
#     nn.Linear(in_dim, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.ReLU(),
#     nn.Linear(16, 1),  # Raw logits (BCEWithLogitsLoss handles sigmoid internally!)
# )
# criterion_m1 = nn.BCEWithLogitsLoss()
# optimizer_m1 = torch.optim.Adam(m1_model.parameters(), lr=1e-2)
# for epoch in range(200):
#     m1_model.train()
#     optimizer_m1.zero_grad()
#     logits = m1_model(X_train_t)
#     loss = criterion_m1(logits, y_train_clf_t)
#     loss.backward()
#     optimizer_m1.step()
#     if (epoch + 1) % 50 == 0:
#         m1_model.eval()
#         with torch.no_grad():
#             tr_probs = torch.sigmoid(logits).numpy().ravel()
#             tr_acc = accuracy_score(y_train_clf, tr_probs >= 0.5)
#             val_probs = torch.sigmoid(m1_model(X_val_t)).numpy().ravel()
#             val_acc = accuracy_score(y_val_clf, val_probs >= 0.5)
#             val_auc = roc_auc_score(y_val_clf, val_probs)
#         print(
#             f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | "
#             f"Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | Val ROC-AUC: {val_auc:.4f}"
#         )

# ==============================================================================
# MODULE 2: LayerNorm, Dropout, AdamW Weight Decay, Grad Clipping & model.eval()
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 2: StabilizedMLP (LayerNorm + GELU + Dropout + AdamW + GradClip)")
print("=" * 70)


class StabilizedMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, dropout_p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


torch.manual_seed(42)
m2_model = StabilizedMLP(in_features=in_dim, hidden_dim=64, dropout_p=0.3)
criterion_m2 = nn.BCEWithLogitsLoss()
optimizer_m2 = torch.optim.AdamW(m2_model.parameters(), lr=3e-3, weight_decay=1e-2)

for epoch in range(200):
    m2_model.train()  # Dropout active!
    optimizer_m2.zero_grad()
    logits = m2_model(X_train_t)
    loss = criterion_m2(logits, y_train_clf_t)
    loss.backward()
    nn.utils.clip_grad_norm_(m2_model.parameters(), max_norm=1.0)  # Exploding gradient guard
    optimizer_m2.step()

    if (epoch + 1) % 50 == 0:
        m2_model.eval()  # Dropout off!
        with torch.no_grad():
            tr_probs = torch.sigmoid(m2_model(X_train_t)).numpy().ravel()
            tr_acc = accuracy_score(y_train_clf, tr_probs >= 0.5)
            val_logits = m2_model(X_val_t)
            val_loss = criterion_m2(val_logits, y_val_clf_t).item()
            val_probs = torch.sigmoid(val_logits).numpy().ravel()
            val_acc = accuracy_score(y_val_clf, val_probs >= 0.5)
            val_auc = roc_auc_score(y_val_clf, val_probs)
        print(
            f"Epoch {epoch+1:3d} | Val Loss: {val_loss:.4f} | "
            f"Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | Val ROC-AUC: {val_auc:.4f}"
        )

# ==============================================================================
# MODULE 3: Kaiming/Xavier Init, CosineAnnealingLR, DataLoader & Early Stopping
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 3: DeepReLUNet (He/Xavier Init + CosineAnnealingLR + Test Eval)")
print("=" * 70)


class DeepReLUNet(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64, out_dim: int = 1, dropout_p: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout_p)
        self.out = nn.Linear(hidden_dim // 2, out_dim)

        # He / Kaiming init for ReLU layers; Xavier init for output layer
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.fc1(x)))
        h = self.drop2(self.act2(self.fc2(h)))
        return self.out(h)


def train_with_cosine_and_early_stop(model, train_loader, X_val_tensor, y_val_tensor, criterion, epochs=120, lr=3e-3):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_tensor), y_val_tensor).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) in (1, 60, epochs):
            print(f"  Epoch {epoch+1:3d} | LR: {scheduler.get_last_lr()[0]:.6f} | Val Loss: {val_loss:.4f}")

    model.load_state_dict(best_state)
    return model, best_val_loss


# 1. Classification with DataLoader + pos_weight (Imbalance) + CosineAnnealingLR
torch.manual_seed(42)
clf_loader = DataLoader(TensorDataset(X_train_t, y_train_clf_t), batch_size=32, shuffle=True)
pos_weight = torch.tensor([(y_train_clf == 0).sum() / (y_train_clf == 1).sum()], dtype=torch.float32)

print("[Classification: DeepReLUNet -> math >= 80]")
m3_clf = DeepReLUNet(in_dim, hidden_dim=64, out_dim=1, dropout_p=0.25)
m3_clf, best_clf_vloss = train_with_cosine_and_early_stop(
    m3_clf, clf_loader, X_val_t, y_val_clf_t, nn.BCEWithLogitsLoss(pos_weight=pos_weight), epochs=120, lr=3e-3
)
m3_clf.eval()
with torch.no_grad():
    test_clf_probs = torch.sigmoid(m3_clf(X_test_t)).numpy().ravel()
print(
    f"FINAL TEST Clf (PyTorch MLP) -> Best Val Loss: {best_clf_vloss:.4f} | "
    f"Test Acc: {accuracy_score(y_test_clf, test_clf_probs >= 0.5):.4f} | "
    f"ROC-AUC: {roc_auc_score(y_test_clf, test_clf_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_test_clf, test_clf_probs):.4f}"
)

# 2. Regression with DataLoader + HuberLoss + CosineAnnealingLR (math score)
torch.manual_seed(42)
reg_loader = DataLoader(TensorDataset(X_train_t, y_train_reg_t), batch_size=32, shuffle=True)

print("\n[Regression: DeepReLUNet -> math score]")
m3_reg = DeepReLUNet(in_dim, hidden_dim=64, out_dim=1, dropout_p=0.15)
m3_reg, best_reg_vloss = train_with_cosine_and_early_stop(
    m3_reg, reg_loader, X_val_t, y_val_reg_t, nn.HuberLoss(delta=1.35), epochs=150, lr=1e-2
)
m3_reg.eval()
with torch.no_grad():
    test_reg_preds = m3_reg(X_test_t).numpy().ravel()
print(
    f"FINAL TEST Reg (PyTorch MLP) -> Best Val Loss: {best_reg_vloss:.4f} | "
    f"Test MAE: {mean_absolute_error(y_test_reg, test_reg_preds):.3f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, test_reg_preds)):.3f} | "
    f"R^2: {r2_score(y_test_reg, test_reg_preds):.4f}"
)

# ==============================================================================
# PHASE 4 + ADVANCED TRACK: Tabular Skip Connection (ResNet) + INT8 Quantization & Save
# ==============================================================================
print("\n" + "=" * 70)
print("PHASE 4 + ADV TRACK: TabularResNet (y = F(x) + x), INT8 Quant & .pt Save")
print("=" * 70)


class TabularResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout_p: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + x)  # Skip connection: y = F(x) + x


class TabularResNet(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.res = TabularResidualBlock(hidden_dim, dropout_p=0.2)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.res(self.stem(x)))


torch.manual_seed(42)
res_clf = TabularResNet(in_dim, hidden_dim=64)
res_clf, res_vloss = train_with_cosine_and_early_stop(
    res_clf, clf_loader, X_val_t, y_val_clf_t, nn.BCEWithLogitsLoss(pos_weight=pos_weight), epochs=100, lr=3e-3
)
res_clf.eval()
with torch.no_grad():
    res_probs = torch.sigmoid(res_clf(X_test_t)).numpy().ravel()
print(
    f"TabularResNet Test Clf -> Acc: {accuracy_score(y_test_clf, res_probs >= 0.5):.4f} | "
    f"ROC-AUC: {roc_auc_score(y_test_clf, res_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_test_clf, res_probs):.4f}"
)


# INT8 Symmetric Weight Quantization (FP32 -> INT8, 4x memory reduction)
def quantize_int8_symmetric(w: torch.Tensor):
    max_abs = w.abs().max().item()
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q = torch.clamp(torch.round(w / scale), -128, 127).to(torch.int8)
    dequant = q.to(w.dtype) * scale
    return q, dequant, scale


w_fc1 = m3_clf.fc1.weight.detach()
q_w, dq_w, q_scale = quantize_int8_symmetric(w_fc1)
rel_err = ((w_fc1 - dq_w).norm() / w_fc1.norm()).item()
print(
    f"\nINT8 Weight Quant (m3_clf.fc1) -> Shape: {tuple(q_w.shape)} | "
    f"FP32 bytes: {w_fc1.numel() * 4} -> INT8 bytes: {q_w.numel()} | Rel Error: {rel_err:.5f}"
)

# Save & Reload PyTorch Production Checkpoints (.pt)
DL_DIR = Path(__file__).resolve().parent
torch.save(m3_clf.state_dict(), DL_DIR / "student_mlp_clf_v1.pt")
torch.save(m3_reg.state_dict(), DL_DIR / "student_mlp_reg_v1.pt")

reloaded_clf = DeepReLUNet(in_dim, hidden_dim=64, out_dim=1, dropout_p=0.25)
reloaded_clf.load_state_dict(torch.load(DL_DIR / "student_mlp_clf_v1.pt", weights_only=True))
reloaded_clf.eval()
with torch.no_grad():
    p0 = torch.sigmoid(reloaded_clf(X_test_t[:1])).item()
print(f"Saved & Reloaded .pt Checkpoints -> Test Student #0 High_Scorer Prob: {p0:.4f}")

# Note (CNN/ViT, RNN/LSTM/Transformers, RoPE/KV Cache/LoRA, DDP/FSDP, Diffusion — SKIPPED):
# Ye architectures Images (2D/3D), Text Sequences, ya Multi-GPU LLMs ke liye hote hain;
# 1000-row tabular CSV (StudentsPerformance.csv) par apply nahi hote.
