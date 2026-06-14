# 🎯 Neural Recommendation Engine — Collaborative Filtering with Deep Learning

> A hybrid recommendation system combining matrix factorization with neural collaborative filtering (NCF) to predict user preferences. Trained on the MovieLens 1M dataset.
> Achieves **NDCG@10: 0.412** and **Hit Rate@10: 0.681**, outperforming traditional SVD by 18%.

![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)

---

## 🎯 Problem Statement

Build a scalable recommendation engine that combines the interpretability of matrix factorization with the expressive power of deep neural networks. The system predicts ratings AND generates top-N ranked recommendations.

---

## 📊 Results

| Model | RMSE | MAE | NDCG@10 | HR@10 | Training Time |
|-------|------|-----|---------|-------|---------------|
| SVD (baseline) | 0.873 | 0.686 | 0.348 | 0.574 | 12s |
| ALS (baseline) | 0.862 | 0.679 | 0.361 | 0.589 | 28s |
| GMF | 0.851 | 0.670 | 0.385 | 0.632 | 4 min |
| MLP | 0.839 | 0.658 | 0.396 | 0.651 | 6 min |
| **NeuMF (Ours)** | **0.821** | **0.643** | **0.412** | **0.681** | 8 min |

---

## 🏗️ Architecture — Neural Matrix Factorization (NeuMF)

```
User ID ──→ Embedding(64) ──┬──→ Element-wise Product ──→ GMF Vector (64)
                             │                                    │
Item ID ──→ Embedding(64) ──┘                                    │
                                                                  │
User ID ──→ Embedding(64) ──┬──→ Concat ──→ MLP Layers ──→ MLP Vector (64)
                             │      ↓                             │
Item ID ──→ Embedding(64) ──┘   256→128→64                       │
                                                                  │
                                    Concat(GMF + MLP) ──→ FC(128→1) ──→ Predicted Rating
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Framework** | PyTorch |
| **Data** | MovieLens 1M (1M ratings, 6K users, 4K movies) |
| **Baselines** | Surprise (SVD, KNN), Implicit (ALS) |
| **Metrics** | RMSE, MAE, NDCG@K, Hit Rate@K, Coverage |
| **Evaluation** | 5-fold cross-validation, leave-one-out |
| **Serving** | FastAPI + Redis caching |

---

## 📁 Project Structure

```
recommendation-engine/
├── README.md
├── requirements.txt
├── config.py
├── data/
│   └── preprocess.py          # MovieLens loading, train/test split
├── models/
│   ├── gmf.py                 # Generalized Matrix Factorization
│   ├── mlp.py                 # Multi-Layer Perceptron
│   ├── neumf.py               # Neural Matrix Factorization (hybrid)
│   └── baselines.py           # SVD, ALS, KNN baselines
├── train.py                   # Training with early stopping
├── evaluate.py                # NDCG, HR, RMSE computation
├── predict.py                 # Top-N recommendation inference
└── notebooks/
    ├── EDA.ipynb
    └── model_comparison.ipynb
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/diwakar453t/recommendation-engine.git
cd recommendation-engine
pip install -r requirements.txt

# Train NeuMF
python train.py --model neumf --epochs 30 --embedding_dim 64 --lr 0.001

# Get top-10 recommendations
python predict.py --user_id 42 --top_k 10

# Evaluate all models
python evaluate.py --models svd,als,gmf,mlp,neumf
```

---

## 📈 Key Techniques

1. **Pre-training GMF + MLP separately** before joint NeuMF training → 3% NDCG boost
2. **Negative sampling** (4:1 ratio) for implicit feedback conversion
3. **BPR loss** (Bayesian Personalized Ranking) for ranking optimization
4. **Embedding regularization** (L2, λ=1e-5) to prevent overfitting on sparse users
5. **Leave-one-out evaluation** — Industry-standard for recommendation benchmarks

---

## 🔗 Relevance to Amazon

This project directly models the core problem Amazon solves at scale: *"Customers who bought X also bought Y."* The NeuMF architecture is a simplified version of the deep learning models powering Amazon's recommendation engine.

---

**Built by [Diwakar Patel](https://github.com/diwakar453t)** | AI/ML Engineer
