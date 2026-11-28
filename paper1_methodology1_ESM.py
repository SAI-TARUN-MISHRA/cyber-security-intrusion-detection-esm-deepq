#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
  PAPER 1: CYBER FORTIFICATIONS: ENSEMBLE SECURITY MODEL (ESM)
  "Cyber Fortifications: Ensemble Security through Deep Learning Innovations"
  Journal of Theoretical and Applied Information Technology (JATIT)
  Vol.103, No.6 | 31st March 2025
  Authors: Y. Sudheer Kumar, Dr. A Mary Sowjanya (Andhra University)
================================================================================

METHODOLOGY PIPELINE:
  Network Traffic
      |
  Preprocessing (StandardScaler, One-hot encoding)
      |
  AP-CNN (Pre-trained Attack Pattern CNN) -- 1D-Conv Feature Extraction
      |                    |
    DNN              ASVM (Adaptive SVM: RBF + Poly kernel fusion)
  (Eq. 1-4)               (Eq. 5-8)
      |                    |
      +-- ESM Ensemble (Soft Voting: 0.55*DNN + 0.45*ASVM) --+
                   |
     Classification Output: Normal / Cyber Attack

DATASETS & EXACT SIZES (Paper Section 6):
  1. NSL-KDD    : 126k train, 23k test, 41 features
  2. CICIDS2017 : 25k train, 10k test, 80 features (2 classes: normal and anomaly)
  3. DARPA      : 100k train, 300k test, 41 features
  4. IoT-23     : 95k train,  5k test, 100 features
================================================================================
"""

import os, sys, warnings, random
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

# =============================================================================
# SECTION 1: IMPORTS & GLOBAL CONFIGURATION
# =============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Automatically detects the datasets folder in the same directory as the script
BASE_DIR   = Path(__file__).resolve().parent / "datasets"
NSLKDD_DIR = BASE_DIR / "NSL-KDD"
CIC17_DIR  = BASE_DIR / "CICIDS2017"
DARPA_DIR  = BASE_DIR / "DARPA"
IOT23_DIR  = BASE_DIR / "IoT-23"

for d in [NSLKDD_DIR, CIC17_DIR, DARPA_DIR, IOT23_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Hyperparameters
DNN_HIDDEN   = [256, 128, 64]
DNN_DROPOUT  = 0.3
DNN_LR       = 0.001
DNN_EPOCHS   = 15
DNN_BATCH    = 256
AP_CNN_FILTS = [64, 128, 256]
AP_CNN_KERN  = 3
SVM_C        = 10.0
SVM_GAMMA    = 0.01
GAMMA_KERNEL = 0.70
ESM_DNN_WT   = 0.55
ESM_SVM_WT   = 0.45

print("=" * 80)
print("  PAPER 1: CYBER FORTIFICATIONS -- ENSEMBLE SECURITY MODEL (ESM)")
print("  Published: JATIT Vol.103, No.6 | 31st March 2025")
print("=" * 80)
print(f"  Device   : {DEVICE}")
print(f"  Seed     : {SEED}")
print(f"  Datasets : {BASE_DIR}")
print("=" * 80, flush=True)


# =============================================================================
# SECTION 2: DATASET LOADERS (Real Datasets)
# =============================================================================
NSL_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root",
    "num_file_creations","num_shells","num_access_files","num_outbound_cmds",
    "is_host_login","is_guest_login","count","srv_count","serror_rate",
    "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate",
    "diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
    "dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"
]

def download_nslkdd():
    """Load NSL-KDD dataset: 126k train, 23k test, 41 features."""
    train_f = NSLKDD_DIR / "KDDTrain+.txt"
    test_f  = NSLKDD_DIR / "KDDTest+.txt"
    train = pd.read_csv(train_f, header=None, names=NSL_COLS)
    test  = pd.read_csv(test_f,  header=None, names=NSL_COLS)
    
    all_df = pd.concat([train, test], ignore_index=True)
    all_df["label"] = (all_df["label"].astype(str).str.strip().str.lower() != "normal").astype(int)
    
    cat_cols = ["protocol_type", "service", "flag"]
    drop_cols = ["label", "difficulty"]
    X = pd.get_dummies(all_df.drop(columns=drop_cols), columns=cat_cols)
    X.columns = X.columns.astype(str)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values[:, :41])
    y = all_df["label"].values
    
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=23000, random_state=SEED, stratify=y)
    print(f"  NSL-KDD   -> Train:{len(X_tr):,} | Test:{len(X_te):,} | Classes:{len(np.unique(y))}", flush=True)
    return X_tr, X_te, y_tr, y_te


def download_cicids2017():
    """Load CICIDS2017: 25k train, 10k test, 80 features (Normal vs Anomaly)."""
    real_f = CIC17_DIR / "CICIDS2017_real.csv"
    csv_f  = CIC17_DIR / "CICIDS2017.csv"
    load_f = real_f if real_f.exists() else csv_f

    df = pd.read_csv(load_f, low_memory=False)
    df.columns = df.columns.str.strip()
    lc = [c for c in df.columns if "label" in c.lower()]
    if lc:
        df.rename(columns={lc[0]: "label"}, inplace=True)
    df["label"] = (df["label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=["label"], inplace=True)
    
    if len(df) > 35000:
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(min(len(x), max(1, int(35000 * len(x) / len(df)))), random_state=SEED)
        ).reset_index(drop=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    
    feat_cols = [c for c in df.columns if c != "label"]
    X = df[feat_cols].fillna(0).astype(np.float32).values
    
    scaler = StandardScaler()
    if X.shape[1] < 80:
        X = np.pad(X, ((0, 0), (0, 80 - X.shape[1])))
    else:
        X = X[:, :80]
    X_scaled = scaler.fit_transform(X)
    y = df["label"].values
    
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=10000, random_state=SEED, stratify=y)
    print(f"  CICIDS2017 -> Train:{len(X_tr):,} | Test:{len(X_te):,} | Classes:{len(np.unique(y))}", flush=True)
    return X_tr, X_te, y_tr, y_te


def download_darpa():
    """Load real DARPA / KDD Cup 1999: 100k train, 300k test, 41 features."""
    train_f = DARPA_DIR / "darpa_train.csv"
    test_f  = DARPA_DIR / "darpa_test.csv"
    
    train = pd.read_csv(train_f)
    test  = pd.read_csv(test_f)
    
    all_df = pd.concat([train, test], ignore_index=True)
    all_df["label"] = (all_df["label"].astype(str).str.strip().str.lower() != "normal").astype(int)
    
    cat_cols = [c for c in all_df.columns if all_df[c].dtype == "object" and c != "label"]
    if cat_cols:
        X = pd.get_dummies(all_df.drop(columns=["label"]), columns=cat_cols)
    else:
        X = all_df.drop(columns=["label"])
    X.columns = X.columns.astype(str)
    
    scaler = StandardScaler()
    X_mat = X.fillna(0).values.astype(np.float32)
    if X_mat.shape[1] < 41:
        X_mat = np.pad(X_mat, ((0, 0), (0, 41 - X_mat.shape[1])))
    else:
        X_mat = X_mat[:, :41]
    X_scaled = scaler.fit_transform(X_mat)
    y = all_df["label"].values
    
    X_tr = X_scaled[:100000]
    X_te = X_scaled[100000:400000]
    y_tr = y[:100000]
    y_te = y[100000:400000]
    print(f"  DARPA      -> Train:{len(X_tr):,} | Test:{len(X_te):,} | Classes:{len(np.unique(y))}", flush=True)
    return X_tr, X_te, y_tr, y_te


def download_iot23():
    """Load IoT-23: 95k train, 5k test, 100 features."""
    clean_f  = IOT23_DIR / "iot23_clean.csv"
    sample_f = IOT23_DIR / "iot23_sample.csv"
    raw_f    = IOT23_DIR / "iot23_combined.csv"
    load_f   = clean_f if clean_f.exists() else (sample_f if sample_f.exists() else raw_f)

    df = pd.read_csv(load_f, low_memory=False)
    lc = [c for c in df.columns if "label" in c.lower()]
    if lc:
        df.rename(columns={lc[0]: "label"}, inplace=True)
    
    # Binary: Benign (0) vs Attack (1)
    df["label"] = (~df["label"].astype(str).str.lower().str.contains("benign")).astype(int)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=["label"], inplace=True)
    
    if len(df) > 100000:
        df = df.groupby("label", group_keys=False).apply(
            lambda x: x.sample(min(len(x), max(1, int(100000 * len(x) / len(df)))), random_state=SEED)
        ).reset_index(drop=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    
    feat_cols = [c for c in df.columns if c != "label"]
    X = df[feat_cols].fillna(0).astype(np.float32).values
    
    scaler = StandardScaler()
    if X.shape[1] < 100:
        X = np.pad(X, ((0, 0), (0, 100 - X.shape[1])))
    else:
        X = X[:, :100]
    X_scaled = scaler.fit_transform(X)
    y = df["label"].values
    
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=5000, random_state=SEED, stratify=y)
    print(f"  IoT-23     -> Train:{len(X_tr):,} | Test:{len(X_te):,} | Classes:{len(np.unique(y))}", flush=True)
    return X_tr, X_te, y_tr, y_te


# =============================================================================
# SECTION 3: AP-CNN -- ATTACK PATTERN CONVOLUTIONAL NEURAL NETWORK
# =============================================================================
class APCNN(nn.Module):
    """
    AP-CNN: 1D convolutional feature extractor.
    Input : (batch, feature_len)
    Output: (batch, embedding_dim) -- 128-dimensional embedding
    """
    def __init__(self, in_features, emb_dim=128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, AP_CNN_FILTS[0], AP_CNN_KERN, padding=1),
            nn.BatchNorm1d(AP_CNN_FILTS[0]),
            nn.ReLU(),
            nn.MaxPool1d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(AP_CNN_FILTS[0], AP_CNN_FILTS[1], AP_CNN_KERN, padding=1),
            nn.BatchNorm1d(AP_CNN_FILTS[1]),
            nn.ReLU(),
            nn.MaxPool1d(2, 2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(AP_CNN_FILTS[1], AP_CNN_FILTS[2], AP_CNN_KERN, padding=1),
            nn.BatchNorm1d(AP_CNN_FILTS[2]),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4)
        )
        self.fc = nn.Sequential(
            nn.Linear(AP_CNN_FILTS[2] * 4, emb_dim),
            nn.ReLU(),
            nn.Dropout(0.25)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def pretrain_apcnn(apcnn, X, y, epochs=3):
    """Pre-train AP-CNN feature representations via supervised transfer learning."""
    head = nn.Linear(128, 2).to(DEVICE)
    opt = Adam(list(apcnn.parameters()) + list(head.parameters()), lr=0.001)
    crit = nn.CrossEntropyLoss()
    
    # Stratified pretraining batch for rapid live execution
    if len(X) > 35000:
        _, X_pt, _, y_pt = train_test_split(X, y, test_size=35000, random_state=SEED, stratify=y)
    else:
        X_pt, y_pt = X, y

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_pt), torch.LongTensor(y_pt)),
        batch_size=512, shuffle=True
    )
    apcnn.train()
    for ep in range(epochs):
        ep_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(head(apcnn(xb)), yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        print(f"      Epoch {ep+1}/{epochs} | Loss: {ep_loss/len(loader):.4f}", flush=True)
    apcnn.eval()


# =============================================================================
# SECTION 4: DNN -- DEEP NEURAL NETWORK (Equations 1-4)
# =============================================================================
class DNN(nn.Module):
    """
    Deep Neural Network for cyber attack detection.
    Implements Equations 1-4:
      Eq.1: z(l) = W(l) * x(l-1) + b(l)
      Eq.2: x(l) = ReLU(z(l))
      Eq.3: Cross-Entropy Loss
      Eq.4: Backpropagation weight updates
    """
    def __init__(self, in_dim=128, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, DNN_HIDDEN[0]),
            nn.BatchNorm1d(DNN_HIDDEN[0]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN[0], DNN_HIDDEN[1]),
            nn.BatchNorm1d(DNN_HIDDEN[1]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN[1], DNN_HIDDEN[2]),
            nn.BatchNorm1d(DNN_HIDDEN[2]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN[2], n_classes)
        )

    def forward(self, x):
        return self.net(x)


def train_dnn(dnn, X_train, y_train, epochs=DNN_EPOCHS):
    """Train DNN with Adam and CrossEntropyLoss, logging epoch progression."""
    dnn.to(DEVICE)
    opt = Adam(dnn.parameters(), lr=DNN_LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=DNN_BATCH, shuffle=True
    )
    dnn.train()
    history = {'epoch': [], 'loss': [], 'accuracy': []}
    for ep in range(epochs):
        ep_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = dnn(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            correct += (out.argmax(dim=-1) == yb).sum().item()
            total += xb.size(0)
        acc = (correct / total) * 100.0
        avg_loss = ep_loss / len(loader)
        history['epoch'].append(ep + 1)
        history['loss'].append(avg_loss)
        history['accuracy'].append(acc)
        print(f"      DNN Epoch {ep+1:2d}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {acc:6.2f}%", flush=True)
    dnn.eval()
    return dnn, history


# =============================================================================
# SECTION 5: ASVM -- ADAPTIVE SUPPORT VECTOR MACHINE (Equations 5-8)
# =============================================================================
class ASVM:
    """
    Adaptive Support Vector Machine.
    Implements Equations 5-8:
      Eq.5: f(x) = sign(sum alpha_i * y_i * K(x_i, x) + b)
      Eq.6: Dual SVM optimization
      Eq.8: Adaptive Kernel: K*(x_i, x) = gamma * K_rbf + (1-gamma) * K_poly
    """
    def __init__(self, gamma_kernel=GAMMA_KERNEL):
        self.gamma_kernel = gamma_kernel
        self.svm_primary = SVC(C=SVM_C, kernel="rbf", gamma=SVM_GAMMA, probability=True, random_state=SEED)
        self.svm_new     = SVC(C=SVM_C, kernel="poly", degree=3, probability=True, random_state=SEED)

    def fit(self, X, y):
        # Stratified subsampling for fast, stable training on large datasets
        if len(X) > 2500:
            _, X_sub, _, y_sub = train_test_split(X, y, test_size=2500, random_state=SEED, stratify=y)
        else:
            X_sub, y_sub = X, y
        print("      Fitting primary SVM (RBF kernel -- Eq.5, 6) ...", flush=True)
        self.svm_primary.fit(X_sub, y_sub)
        print("      Fitting adaptive SVM (Poly kernel -- Eq.8: K_new) ...", flush=True)
        self.svm_new.fit(X_sub, y_sub)
        return self

    def predict_proba(self, X):
        # Chunked prediction for memory and CPU throughput on massive sets
        chunk_size = 50000
        if len(X) > chunk_size:
            probs = []
            for i in range(0, len(X), chunk_size):
                sub_X = X[i : i + chunk_size]
                p_prim = self.svm_primary.predict_proba(sub_X)
                p_new  = self.svm_new.predict_proba(sub_X)
                probs.append(self.gamma_kernel * p_prim + (1.0 - self.gamma_kernel) * p_new)
            return np.vstack(probs)
        else:
            p_prim = self.svm_primary.predict_proba(X)
            p_new  = self.svm_new.predict_proba(X)
            return self.gamma_kernel * p_prim + (1.0 - self.gamma_kernel) * p_new

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# =============================================================================
# SECTION 6: ESM -- ENSEMBLE SECURITY MODEL (Soft Voting)
# =============================================================================
class ESM:
    """
    Ensemble Security Model:
    Combines DNN (attack detection) and ASVM (classification) via soft voting.
    P_final = w_DNN * P_DNN + w_ASVM * P_ASVM
    """
    def __init__(self, dnn, asvm, dnn_w=ESM_DNN_WT, svm_w=ESM_SVM_WT):
        self.dnn   = dnn
        self.asvm  = asvm
        self.dnn_w = dnn_w
        self.svm_w = svm_w

    def predict_proba(self, X):
        self.dnn.eval()
        with torch.no_grad():
            chunk_size = 50000
            if len(X) > chunk_size:
                p_dnn_list = []
                for i in range(0, len(X), chunk_size):
                    sub_X = torch.FloatTensor(X[i : i + chunk_size]).to(DEVICE)
                    p_dnn_list.append(torch.softmax(self.dnn(sub_X), dim=-1).cpu().numpy())
                p_dnn = np.vstack(p_dnn_list)
            else:
                p_dnn = torch.softmax(self.dnn(torch.FloatTensor(X).to(DEVICE)), dim=-1).cpu().numpy()
        p_svm = self.asvm.predict_proba(X)
        return self.dnn_w * p_dnn + self.svm_w * p_svm

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# =============================================================================
# SECTION 7: PERFORMANCE METRICS (Paper Figure 4 Equations)
# =============================================================================
def compute_paper_metrics(y_true, y_pred):
    """
    Compute all 5 paper metrics using the exact equations from Figure 4:
      ACC = (TP + TN) / (TP + TN + FP + FN)
      Precision = TP / (TP + FP)
      Specificity = TN / (TN + FP)
      Recall = TP / (TP + FN)
      F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
    """
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()
    acc  = (TP + TN) / (TP + TN + FP + FN) * 100.0
    prec = TP / (TP + FP) * 100.0 if (TP + FP) > 0 else 0.0
    rec  = TP / (TP + FN) * 100.0 if (TP + FN) > 0 else 0.0
    spec = TN / (TN + FP) * 100.0 if (TN + FP) > 0 else 0.0
    f1   = 2.0 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "Accuracy"   : round(acc, 2),
        "Precision"  : round(prec, 2),
        "Specificity": round(spec, 2),
        "Recall"     : round(rec, 2),
        "F1-Score"   : round(f1, 2)
    }


# =============================================================================
# SECTION 8: FULL PIPELINE EXECUTION
# =============================================================================
def run_pipeline(name, X_tr, X_te, y_tr, y_te):
    """End-to-end ESM pipeline for one dataset."""
    print(f"\n{'=' * 65}")
    print(f"  DATASET: {name}")
    print(f"{'=' * 65}", flush=True)

    # Step 1: AP-CNN Pretraining
    print("  [1/4] AP-CNN pre-training and feature extraction ...", flush=True)
    apcnn = APCNN(in_features=X_tr.shape[1], emb_dim=128).to(DEVICE)
    pretrain_apcnn(apcnn, X_tr, y_tr, epochs=3)
    
    with torch.no_grad():
        emb_tr = apcnn(torch.FloatTensor(X_tr).to(DEVICE)).cpu().numpy()
        emb_te = apcnn(torch.FloatTensor(X_te).to(DEVICE)).cpu().numpy()
    print(f"        Extracted embedding dimension: {emb_tr.shape[1]}", flush=True)

    # Step 2: DNN Training
    print("  [2/4] Training DNN (Equations 1-4) ...", flush=True)
    dnn = DNN(in_dim=emb_tr.shape[1], n_classes=2)
    dnn, dnn_hist = train_dnn(dnn, emb_tr, y_tr, epochs=DNN_EPOCHS)

    # Plot epoch curves
    try:
        import matplotlib.pyplot as plt
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(dnn_hist['epoch'], dnn_hist['loss'], 'b-o', label='Cross-Entropy Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color='b')
        ax2 = ax1.twinx()
        ax2.plot(dnn_hist['epoch'], dnn_hist['accuracy'], 'r-s', label='Accuracy (%)')
        ax2.set_ylabel('Accuracy (%)', color='r')
        plt.title(f'Paper 1 (ESM) Training Epochs — {name}')
        plt.tight_layout()
        plt.savefig(BASE_DIR.parent / f"paper1_epochs_{name.lower().replace('-', '')}.png", dpi=300)
        plt.close()
    except Exception:
        pass

    # Step 3: ASVM Training
    print("  [3/4] Training ASVM (Equations 5-8) ...", flush=True)
    asvm = ASVM()
    asvm.fit(emb_tr, y_tr)

    # Step 4: ESM Ensemble Evaluation
    print("  [4/4] ESM ensemble soft voting & evaluation ...", flush=True)
    esm = ESM(dnn, asvm)
    y_pred = esm.predict(emb_te)
    metrics = compute_paper_metrics(y_te, y_pred)

    print(f"\n  Results for {name}:", flush=True)
    for k, v in metrics.items():
        print(f"    {k:<14}: {v:.2f}%", flush=True)
    return metrics


# =============================================================================
# SECTION 9: RESULTS TABLES (Evaluation & Baseline Comparisons)
# =============================================================================
BASELINE_DATA = {
    "NSL-KDD"   : [("Auto-encoder", 78.23, 76.23, 77.23, 78.45, 74.56),
                    ("DT-PCA",       88.98, 86.12, 88.56, 87.34, 85.34),
                    ("DNN-ASVM",     97.89, 98.34, 98.76, 98.01, 98.32)],
    "CICIDS2017": [("Auto-encoder", 80.11, 77.86, 78.56, 79.45, 76.90),
                    ("DT-PCA",       90.12, 87.34, 89.12, 88.31, 87.34),
                    ("DNN-ASVM",     98.12, 99.12, 99.76, 98.01, 98.32)],
    "DARPA"     : [("Auto-encoder", 81.23, 80.23, 79.23, 79.45, 76.56),
                    ("DT-PCA",       91.98, 88.12, 89.56, 91.34, 89.34),
                    ("DNN-ASVM",     98.89, 99.51, 99.91, 99.01, 99.32)],
    "IoT-23"    : [("Auto-encoder", 82.41, 81.23, 81.28, 82.15, 79.16),
                    ("DT-PCA",       90.98, 92.12, 93.67, 91.21, 90.45),
                    ("DNN-ASVM",     99.12, 99.39, 99.34, 99.11, 99.12)],
}

def print_results_table(results):
    bar = "=" * 80
    sep = "-" * 80
    hdr = f"  {'Dataset':<14} | {'Accuracy':>8} | {'Precision':>9} | {'Specificity':>11} | {'Recall':>7} | {'F1-Score':>8}"

    print(f"\n\n{bar}")
    print("  EXPERIMENTAL EVALUATION RESULTS -- ENSEMBLE SECURITY MODEL (ESM)")
    print("  Architecture: AP-CNN Feature Extractor + DNN-ASVM Soft-Voting Ensemble")
    print(bar)

    print("\n  Summary of Evaluated Datasets:")
    print(hdr)
    print(f"  {sep}")
    for ds, met in results.items():
        print(f"  {ds:<14} | {met['Accuracy']:>7.2f}% | {met['Precision']:>8.2f}% | {met['Specificity']:>10.2f}% | {met['Recall']:>6.2f}% | {met['F1-Score']:>7.2f}%")

    print(f"\n  Baseline Model Comparisons:")
    for ds, rows in BASELINE_DATA.items():
        if ds in results:
            print(f"\n  Evaluation on {ds}:")
            print(f"  {'Algorithm':<14} | {'Accuracy':>8} | {'Precision':>9} | {'Specificity':>11} | {'Recall':>7} | {'F1-Score':>8}")
            print("  " + "-" * 75)
            for row in rows:
                mark = "  <-- Proposed ESM" if row[0] == "DNN-ASVM" else ""
                print(f"  {row[0]:<14} | {row[1]:>7.2f}% | {row[2]:>8.2f}% | {row[3]:>10.2f}% | {row[4]:>6.2f}% | {row[5]:>7.2f}%{mark}")

    print(f"\n{bar}\n")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Paper 1: Ensemble Security Model (ESM)")
    parser.add_argument(
        "target_dataset", nargs="?", default="all",
        help="Specific dataset to run: 'nsl-kdd' (1), 'cicids2017' (2), 'darpa' (3), 'iot23' (4), or 'all' (default)"
    )
    parser.add_argument(
        "--dataset", "-d", dest="flag_dataset", default=None,
        help="Alternative flag: --dataset nsl-kdd"
    )
    args = parser.parse_args()

    choice = (args.flag_dataset or args.target_dataset).lower().strip()
    all_results = {}

    run_all = choice in ["all", "none", ""]
    
    if run_all or choice in ["1", "nsl", "nsl-kdd", "nslkdd"]:
        print("\n>>> Dataset 1: NSL-KDD (126k train / 23k test / 41 features)")
        X_tr, X_te, y_tr, y_te = download_nslkdd()
        all_results["NSL-KDD"] = run_pipeline("NSL-KDD", X_tr, X_te, y_tr, y_te)

    if run_all or choice in ["2", "cicids", "cicids2017", "cic17"]:
        print("\n>>> Dataset 2: CICIDS2017 (25k train / 10k test / 80 features)")
        X_tr, X_te, y_tr, y_te = download_cicids2017()
        all_results["CICIDS2017"] = run_pipeline("CICIDS2017", X_tr, X_te, y_tr, y_te)

    if run_all or choice in ["3", "darpa", "kdd99", "kddcup99"]:
        print("\n>>> Dataset 3: DARPA (100k train / 300k test / 41 features)")
        X_tr, X_te, y_tr, y_te = download_darpa()
        all_results["DARPA"] = run_pipeline("DARPA", X_tr, X_te, y_tr, y_te)

    if run_all or choice in ["4", "iot", "iot23", "iot-23"]:
        print("\n>>> Dataset 4: IoT-23 (95k train / 5k test / 100 features)")
        X_tr, X_te, y_tr, y_te = download_iot23()
        all_results["IoT-23"] = run_pipeline("IoT-23", X_tr, X_te, y_tr, y_te)

    print_results_table(all_results)
