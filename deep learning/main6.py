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

# ==============================================================================
# ADVANCED DEEP LEARNING: Manual Backprop, Norms, Schedulers, AMP, HPO, IG & INT8
# ==============================================================================
print("\n" + "=" * 70)
print("ADVANCED DL: Manual Backprop, EarlyStop, Warmup, AMP, HPO, IG & INT8")
print("=" * 70)

import torch.nn.functional as F

# 1. Manual Backpropagation Demonstration (Verified against PyTorch Autograd)
torch.manual_seed(42)
X_mb = X_train_t[:16]
y_mb = y_train_reg_t[:16] / 100.0
W1 = torch.randn(in_dim, 8, requires_grad=True)
b1 = torch.zeros(8, requires_grad=True)
W2 = torch.randn(8, 1, requires_grad=True)
b2 = torch.zeros(1, requires_grad=True)

z1 = X_mb @ W1 + b1
a1 = torch.relu(z1)
y_hat_mb = a1 @ W2 + b2
loss_mb = torch.mean((y_hat_mb - y_mb) ** 2)
loss_mb.backward()

with torch.no_grad():
    d_yhat = 2.0 * (y_hat_mb - y_mb) / len(X_mb)
    dW2_man = a1.T @ d_yhat
    dW1_man = X_mb.T @ ((d_yhat @ W2.T) * (z1 > 0).float())
    assert torch.allclose(dW2_man, W2.grad, atol=1e-5)
    assert torch.allclose(dW1_man, W1.grad, atol=1e-5)
print("1. Manual Backpropagation verified against PyTorch Autograd (allclose=True).")

# 2. BatchNorm vs LayerNorm Comparison
def train_norm_net(use_bn: bool) -> float:
    torch.manual_seed(42)
    norm_layer = nn.BatchNorm1d(32) if use_bn else nn.LayerNorm(32)
    net = nn.Sequential(nn.Linear(in_dim, 32), norm_layer, nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(40):
        net.train()
        opt.zero_grad()
        crit(net(X_train_t), y_train_clf_t).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        probs = torch.sigmoid(net(X_val_t)).numpy().ravel()
    return float(roc_auc_score(y_val_clf, probs))

bn_auc = train_norm_net(use_bn=True)
ln_auc = train_norm_net(use_bn=False)
print(f"2. BatchNorm Val ROC-AUC: {bn_auc:.4f} | LayerNorm Val ROC-AUC: {ln_auc:.4f}")

# 3. Patience-Based Early Stopping + 4. LR Warmup + 5. ReduceLROnPlateau
torch.manual_seed(42)
es_model = DeepReLUNet(in_dim, hidden_dim=32, out_dim=1, dropout_p=0.2)
es_opt = torch.optim.AdamW(es_model.parameters(), lr=5e-3)
warmup_sched = torch.optim.lr_scheduler.LinearLR(es_opt, start_factor=0.2, total_iters=5)
plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(es_opt, mode="min", factor=0.5, patience=3)
crit_es = nn.BCEWithLogitsLoss()
best_vl, patience, wait, stopped_ep = float("inf"), 8, 0, 60

for ep in range(1, 61):
    es_model.train()
    es_opt.zero_grad()
    crit_es(es_model(X_train_t), y_train_clf_t).backward()
    es_opt.step()
    es_model.eval()
    with torch.no_grad():
        vl = crit_es(es_model(X_val_t), y_val_clf_t).item()
    if ep <= 5:
        warmup_sched.step()
    else:
        plateau_sched.step(vl)
    if vl < best_vl - 1e-4:
        best_vl, wait = vl, 0
    else:
        wait += 1
        if wait >= patience:
            stopped_ep = ep
            break
print(f"3-5. EarlyStopping (patience=8) + Warmup + ReduceLROnPlateau -> Stopped at epoch {stopped_ep}, Best Val Loss: {best_vl:.4f}")

# 6. Gradient Accumulation + 7. Mixed Precision Training (AMP)
amp_device = "cuda" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if amp_device == "cuda" else torch.bfloat16
amp_model = DeepReLUNet(in_dim, hidden_dim=32, out_dim=1, dropout_p=0.2).to(amp_device)
amp_opt = torch.optim.AdamW(amp_model.parameters(), lr=3e-3)
scaler = torch.amp.GradScaler(amp_device, enabled=(amp_device == "cuda"))
loader_acc = DataLoader(TensorDataset(X_train_t, y_train_clf_t), batch_size=32, shuffle=True)
accum_steps = 4

amp_model.train()
amp_opt.zero_grad()
for step_idx, (bx, by) in enumerate(loader_acc, start=1):
    bx, by = bx.to(amp_device), by.to(amp_device)
    with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
        loss_acc = crit_es(amp_model(bx), by) / accum_steps
    scaler.scale(loss_acc).backward()
    if step_idx % accum_steps == 0 or step_idx == len(loader_acc):
        scaler.step(amp_opt)
        scaler.update()
        amp_opt.zero_grad()
print(f"6-7. Gradient Accumulation (steps={accum_steps}) + AMP ({amp_device}/{amp_dtype}) completed.")

# 8. Weight Initialization Comparison (Kaiming vs Xavier)
def eval_init(init_type: str) -> float:
    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, 1))
    for m in net:
        if isinstance(m, nn.Linear):
            if init_type == "kaiming":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(m.weight)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(30):
        net.train()
        opt.zero_grad()
        crit_es(net(X_train_t), y_train_clf_t).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return float(roc_auc_score(y_val_clf, torch.sigmoid(net(X_val_t)).numpy().ravel()))

print(f"8. Weight Init Val ROC-AUC -> Kaiming: {eval_init('kaiming'):.4f} | Xavier: {eval_init('xavier'):.4f}")

# 9. Hyperparameter Optimization (Grid Search on Val ROC-AUC)
best_cfg, best_hpo_auc = None, -1.0
for lr_cand in [1e-3, 3e-3]:
    for hd_cand in [32, 64]:
        torch.manual_seed(42)
        h_net = DeepReLUNet(in_dim, hidden_dim=hd_cand, out_dim=1, dropout_p=0.25)
        h_opt = torch.optim.AdamW(h_net.parameters(), lr=lr_cand)
        for _ in range(30):
            h_net.train()
            h_opt.zero_grad()
            crit_es(h_net(X_train_t), y_train_clf_t).backward()
            h_opt.step()
        h_net.eval()
        with torch.no_grad():
            auc_cand = float(roc_auc_score(y_val_clf, torch.sigmoid(h_net(X_val_t)).numpy().ravel()))
        if auc_cand > best_hpo_auc:
            best_hpo_auc, best_cfg = auc_cand, (lr_cand, hd_cand)
print(f"9. HPO Best Config (lr, hidden_dim): {best_cfg} | Val ROC-AUC: {best_hpo_auc:.4f}")

# 10. Integrated Gradients (Feature Attribution on Test Student #0)
m3_clf.eval()
x_ig = X_test_t[:1].clone().detach()
baseline_ig = torch.zeros_like(x_ig)
alphas_ig = torch.linspace(0.0, 1.0, 21).view(-1, 1)
scaled_inputs = (baseline_ig + alphas_ig * (x_ig - baseline_ig)).requires_grad_(True)
ig_out = m3_clf(scaled_inputs).sum()
ig_grads = torch.autograd.grad(ig_out, scaled_inputs)[0]
ig_attr = ((x_ig - baseline_ig) * ig_grads.mean(dim=0, keepdim=True)).detach().numpy().ravel()
print(f"10. Integrated Gradients (Test #0) -> Top Feature Idx: {int(np.argmax(np.abs(ig_attr)))} | Attr Sum: {ig_attr.sum():.4f}")

# 11. Complete INT8 Inference Pipeline (All Linear Layers Quantized)
q_fc1, dq_fc1, _ = quantize_int8_symmetric(m3_clf.fc1.weight.detach())
q_fc2, dq_fc2, _ = quantize_int8_symmetric(m3_clf.fc2.weight.detach())
q_out, dq_out, _ = quantize_int8_symmetric(m3_clf.out.weight.detach())
with torch.no_grad():
    h1 = F.relu(F.linear(X_test_t, dq_fc1, m3_clf.fc1.bias))
    h2 = F.relu(F.linear(h1, dq_fc2, m3_clf.fc2.bias))
    int8_probs = torch.sigmoid(F.linear(h2, dq_out, m3_clf.out.bias)).numpy().ravel()
    fp32_probs = torch.sigmoid(m3_clf(X_test_t)).numpy().ravel()
print(
    f"11. Complete INT8 Inference -> FP32 Test ROC-AUC: {roc_auc_score(y_test_clf, fp32_probs):.4f} | "
    f"INT8 Test ROC-AUC: {roc_auc_score(y_test_clf, int8_probs):.4f}"
)
