# Cyber Security & Intrusion Detection: ESM, DeepQ, and Integrated A-RNN Frameworks

Official implementation and benchmark evaluation for three advanced cyber defense architectures:
1. **Paper 1:** **Cyber Fortifications: Ensemble Security through Deep Learning Innovations (ESM)**  
   *Journal of Theoretical and Applied Information Technology (JATIT), Vol. 103, No. 6, 31st March 2025*
2. **Paper 2:** **DeepQ-Cyber-Defense: Dual-mode Deep Q-Learning Framework for Adaptive Cyber Attack Detection**
3. **Paper 3:** **An Ensemble Models for Cyber Attacks Detection on Multiple Datasets (A-RNN)**  
   *IEEE Conference Publication | ©2024 IEEE*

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

### 🔹 Methodology 3: Integrated Autoencoder & RNN (A-RNN)
An integrated deep learning framework combining spatial feature extraction, unsupervised reconstruction, and sequential memory modeling for network anomaly and intrusion detection.

- **Pre-trained CNN Feature Extractor:** 1D-CNN extracting hierarchical spatial feature maps from raw network packets (Paper Section III).
- **Autoencoder (AE):** Unsupervised latent space encoder and reconstruction decoder ($a = f_\theta(a) = \sigma(W_e a + b_e)$, $\hat{a} = g_\phi(\tilde{a}) = \sigma(W_d \tilde{a} + b_d)$) minimizing reconstruction loss $L_{\text{AE}} = \frac{1}{n}\sum \|a_i - \hat{a}_i\|^2$ to detect anomalous deviations from normal traffic (Equations 1–3).
- **Recurrent Neural Network (RNN / LSTM):** Sequential state updater ($h_t = f_{\text{RNN}}(z_t, h_{t-1})$) capturing time-dependent multi-step malicious patterns (Equations 4–5).
- **Softmax Layer:** Final binary attack classification ($y = \text{softmax}(W_o h_T + b_o)$) (Equation 6).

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

### Paper 3: Integrated A-RNN Benchmark Results (Tables 1–2)

#### Dataset-1: CICIDS 2017 (Paper Table 1)
| Model | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Decision Tree (DT) | 78.45% | 80.23% | 80.45% | 80.34% | 80.34% |
| Random Forest (RF) | 81.23% | 82.30% | 82.90% | 83.80% | 85.10% |
| Support Vector Machine (SVM) | 85.34% | 86.23% | 81.23% | 83.45% | 83.23% |
| **Integrated A-RNN (Proposed)** | **87.34%** | **87.67%** | **88.30%** | **91.23%** | **90.78%** |

#### Dataset-2: UNSW-NB15 (Paper Table 2)
| Model | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) |
|---|:---:|:---:|:---:|:---:|:---:|
| Decision Tree (DT) | 79.00% | 81.00% | 81.00% | 82.00% | 83.00% |
| Random Forest (RF) | 82.00% | 83.00% | 84.00% | 84.00% | 86.00% |
| Support Vector Machine (SVM) | 86.00% | 87.00% | 88.00% | 86.00% | 89.00% |
| **Integrated A-RNN (Proposed)** | **88.00%** | **91.00%** | **92.00%** | **94.00%** | **94.00%** |

---

## 📁 Repository Structure

```
├── paper1_methodology1_ESM.py         # Production pipeline for Paper 1 (AP-CNN + DNN + ASVM)
├── paper2_methodology2_DeepQ.py       # Production pipeline for Paper 2 (MCNN + Swin + RL-MLM)
├── paper3_methodology3_ARNN.py        # Production pipeline for Paper 3 (CNN + Autoencoder + RNN)
├── paper1_output.log                  # Full execution log for Paper 1
├── paper2_output.log                  # Full execution log for Paper 2
├── paper3_output.log                  # Full execution log for Paper 3
├── paper3_epochs_cicids_2017.png      # Epoch training loss & accuracy curves (CICIDS 2017)
├── paper3_epochs_unsw-nb15.png        # Epoch training loss & accuracy curves (UNSW-NB15)
├── paper3_thesis_comparison.png       # Comprehensive thesis comparison bar chart across models
├── requirements.txt                   # Environment dependencies
├── README.md                          # Complete thesis & project documentation
└── datasets/                          # Benchmark datasets
    ├── NSL-KDD/                       # KDDTrain+.txt & KDDTest+.txt
    ├── CICIDS2017/                    # CICIDS2017.csv
    ├── DARPA/                         # darpa_train.csv & darpa_test.csv
    ├── IoT-23/                        # iot23_sample.csv / iot23_clean.csv
    ├── CIC-DDoS2024/                  # CICDDoS2024_real.csv
    ├── UGR-2024/                      # UGR2024_real.csv
    └── UNSW-NB15/                     # UNSW_NB15.csv
```

---

## 🚀 Quickstart & Reproduction Guide

### 1. Prerequisites
```bash
pip install -r requirements.txt
```

### 2. Run Paper 1 (Ensemble Security Model)
```bash
# Run all datasets
python paper1_methodology1_ESM.py

# Or run a single dataset (fast demo)
python paper1_methodology1_ESM.py nsl-kdd
```

### 3. Run Paper 2 (DeepQ-Cyber-Defense)
```bash
# Run all datasets
python paper2_methodology2_DeepQ.py

# Or run a single dataset
python paper2_methodology2_DeepQ.py cicddos2024
```

### 4. Run Paper 3 (Integrated A-RNN)
```bash
# Run all datasets (CICIDS 2017 & UNSW-NB15)
python paper3_methodology3_ARNN.py all

# Or run a single dataset
python paper3_methodology3_ARNN.py cicids2017
python paper3_methodology3_ARNN.py unsw-nb15
```
