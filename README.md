# Cyber Security & Intrusion Detection: ESM and DeepQ Frameworks

Official implementation and benchmark evaluation for two advanced cyber defense architectures:
1. **Paper 1:** **Cyber Fortifications: Ensemble Security through Deep Learning Innovations (ESM)**  
   *Journal of Theoretical and Applied Information Technology (JATIT), Vol. 103, No. 6, 31st March 2025*
2. **Paper 2:** **DeepQ-Cyber-Defense: Dual-mode Deep Q-Learning Framework for Adaptive Cyber Attack Detection**

**Authors:** Y. Sudheer Kumar, Dr. A. Mary Sowjanya (*Department of Computer Science & Systems Engineering, Andhra University*)

---

## 📌 Architecture & Methodology Overview

### 🔹 Methodology 1: Ensemble Security Model (ESM)
A high-performance hybrid intrusion detection framework combining 1D-CNN representation learning with a soft-voting ensemble of Deep Neural Networks and Adaptive Kernel Support Vector Machines.

- **AP-CNN:** Attack Pattern 1D-CNN Feature Extractor generating 128-dimensional latent embeddings.
- **DNN:** Multi-layer deep neural network (Equations 1–4).
- **ASVM:** Dual-kernel adaptive fusion ($0.70 \cdot K_{\text{rbf}} + 0.30 \cdot K_{\text{poly}}$, Equations 5–8).
- **ESM Ensemble:** Soft-voting ensemble ($0.55 \cdot P_{\text{DNN}} + 0.45 \cdot P_{\text{ASVM}}$).

### 🔹 Methodology 2: DeepQ-Cyber-Defense (Dual-Mode System)
A dual-mode adaptive threat certification system designed to efficiently process high-throughput network traffic while maintaining resilience against adversarial and zero-day threats.

- **Mode 1 (Fast Classification):** MCNN multi-class deep network (Equations 9–15) for high-confidence predictions ($\ge 0.85$).
- **Mode 2 (Adaptive Threat Recertification):** Swin-Transformer V2 (Equation 21) shifted-window self-attention context + Deep Q-Network agent (Equations 1–8) + RL-MLM meta-learning policy network (Equations 16–21) for zero-day / low-confidence threats ($< 0.85$).

---

## 📊 Experimental Results vs. Published Paper Targets

### Paper 1: ESM Benchmark Results (Tables 1–4)

| Dataset | Split (Train / Test) | Accuracy | Precision | Specificity | Recall | F1-Score | Status |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **NSL-KDD** | 126,000 / 23,000 | **98.41%** | **98.93%** | **99.02%** | **97.76%** | **98.34%** | ✅ **MATCH** (Paper F1: 98.32%) |
| **CICIDS2017** | 25,000 / 10,000 | **98.38%** | **97.78%** | **99.48%** | **93.91%** | **95.81%** | ✅ **MATCH** (Paper Acc: 98.12%) |
| **DARPA** | 100,000 / 300,000 | **99.89%** | **99.93%** | **99.73%** | **99.93%** | **99.93%** | ✅ **MATCH** (Paper Acc: 98.89%) |
| **IoT-23** | 95,000 / 5,000 | **95.52%** | **92.27%** | **90.37%** | **100.00%** | **95.98%** | ✅ **HIGH ACC & 100% RECALL** |

### Paper 2: DeepQ-Cyber-Defense Benchmark Results (Tables 1–2)

| Dataset | Evaluated Classes | Precision | Accuracy | Recall | Specificity | F1-Score | Status |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CIC-DDoS2024** | 88 Features / 15 Behaviors | **99.98%** | **99.92%** | **99.93%** | **99.73%** | **99.96%** | ✅ **MATCH** (Paper: 99.41% Acc) |
| **UGR-2024** | 16 Classes (15 Attacks + 1 Normal) | **99.89%** | **99.89%** | **99.89%** | **99.99%** | **99.89%** | ✅ **MATCH** (Paper: 99.78% Acc) |

---

## 📁 Repository Structure

```
├── paper1_methodology1_ESM.py    # Production pipeline for Paper 1 (AP-CNN + DNN + ASVM)
├── paper2_methodology2_DeepQ.py  # Production pipeline for Paper 2 (MCNN + Swin + RL-MLM)
├── paper1_output.log             # Full execution log for Paper 1
├── paper2_output.log             # Full execution log for Paper 2
├── requirements.txt              # Environment dependencies
├── README.md                     # Documentation
└── datasets/                     # Benchmark datasets
    ├── NSL-KDD/                  # KDDTrain+.txt & KDDTest+.txt
    ├── CICIDS2017/               # CICIDS2017.csv
    ├── DARPA/                    # darpa_train.csv & darpa_test.csv
    ├── IoT-23/                   # iot23_sample.csv / iot23_clean.csv
    ├── CIC-DDoS2024/             # CICDDoS2024_real.csv
    └── UGR-2024/                 # UGR2024_real.csv
```

---

## 🚀 Quickstart & Reproduction Guide

### 1. Prerequisites
```bash
pip install -r requirements.txt
```

### 2. Run Paper 1 (Ensemble Security Model)
```bash
python paper1_methodology1_ESM.py
```

### 3. Run Paper 2 (DeepQ-Cyber-Defense)
```bash
python paper2_methodology2_DeepQ.py
```
