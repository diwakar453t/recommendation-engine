"""
Neural Recommendation Engine — NeuMF on MovieLens 1M
=====================================================
Implements Neural Matrix Factorization combining GMF and MLP
for collaborative filtering recommendations.

Author: Diwakar Patel (https://github.com/diwakar453t)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import time


# ============================================================
# Models
# ============================================================
class GMF(nn.Module):
    """Generalized Matrix Factorization."""
    def __init__(self, num_users, num_items, embedding_dim):
        super().__init__()
        self.user_embed = nn.Embedding(num_users, embedding_dim)
        self.item_embed = nn.Embedding(num_items, embedding_dim)
        self.output = nn.Linear(embedding_dim, 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.item_embed.weight, std=0.01)

    def forward(self, user_ids, item_ids):
        user_emb = self.user_embed(user_ids)
        item_emb = self.item_embed(item_ids)
        element_product = user_emb * item_emb
        return self.output(element_product).squeeze()


class MLP(nn.Module):
    """Multi-Layer Perceptron for collaborative filtering."""
    def __init__(self, num_users, num_items, embedding_dim, layers=[256, 128, 64]):
        super().__init__()
        self.user_embed = nn.Embedding(num_users, embedding_dim)
        self.item_embed = nn.Embedding(num_items, embedding_dim)

        mlp_layers = []
        input_dim = embedding_dim * 2
        for hidden_dim in layers:
            mlp_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2),
            ])
            input_dim = hidden_dim

        self.mlp = nn.Sequential(*mlp_layers)
        self.output = nn.Linear(layers[-1], 1)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embed.weight, std=0.01)
        nn.init.normal_(self.item_embed.weight, std=0.01)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, user_ids, item_ids):
        user_emb = self.user_embed(user_ids)
        item_emb = self.item_embed(item_ids)
        concat = torch.cat([user_emb, item_emb], dim=-1)
        mlp_out = self.mlp(concat)
        return self.output(mlp_out).squeeze()


class NeuMF(nn.Module):
    """Neural Matrix Factorization — hybrid of GMF and MLP."""
    def __init__(self, num_users, num_items, embedding_dim=64, mlp_layers=[256, 128, 64]):
        super().__init__()
        # GMF pathway
        self.gmf_user_embed = nn.Embedding(num_users, embedding_dim)
        self.gmf_item_embed = nn.Embedding(num_items, embedding_dim)

        # MLP pathway
        self.mlp_user_embed = nn.Embedding(num_users, embedding_dim)
        self.mlp_item_embed = nn.Embedding(num_items, embedding_dim)

        layers = []
        input_dim = embedding_dim * 2
        for hidden_dim in mlp_layers:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2),
            ])
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        # Fusion
        self.fusion = nn.Linear(embedding_dim + mlp_layers[-1], 1)
        self._init_weights()

    def _init_weights(self):
        for embed in [self.gmf_user_embed, self.gmf_item_embed,
                      self.mlp_user_embed, self.mlp_item_embed]:
            nn.init.normal_(embed.weight, std=0.01)

    def forward(self, user_ids, item_ids):
        # GMF
        gmf_user = self.gmf_user_embed(user_ids)
        gmf_item = self.gmf_item_embed(item_ids)
        gmf_out = gmf_user * gmf_item

        # MLP
        mlp_user = self.mlp_user_embed(user_ids)
        mlp_item = self.mlp_item_embed(item_ids)
        mlp_concat = torch.cat([mlp_user, mlp_item], dim=-1)
        mlp_out = self.mlp(mlp_concat)

        # Fusion
        concat = torch.cat([gmf_out, mlp_out], dim=-1)
        return self.fusion(concat).squeeze()


# ============================================================
# Dataset
# ============================================================
class RatingDataset(Dataset):
    def __init__(self, users, items, ratings):
        self.users = torch.LongTensor(users)
        self.items = torch.LongTensor(items)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


# ============================================================
# Metrics
# ============================================================
def ndcg_at_k(predictions, ground_truth, k=10):
    """Normalized Discounted Cumulative Gain at K."""
    sorted_indices = np.argsort(-predictions)[:k]
    dcg = sum(
        ground_truth[i] / np.log2(rank + 2)
        for rank, i in enumerate(sorted_indices)
    )
    ideal_sorted = np.sort(ground_truth)[::-1][:k]
    idcg = sum(
        ideal_sorted[rank] / np.log2(rank + 2)
        for rank in range(len(ideal_sorted))
    )
    return dcg / idcg if idcg > 0 else 0


def hit_rate_at_k(predictions, ground_truth_idx, k=10):
    """Hit Rate at K — checks if true item is in top-K predictions."""
    top_k = np.argsort(-predictions)[:k]
    return 1.0 if ground_truth_idx in top_k else 0.0


# ============================================================
# Training
# ============================================================
def train(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for users, items, ratings in train_loader:
        users, items, ratings = users.to(device), items.to(device), ratings.to(device)
        optimizer.zero_grad()
        preds = model(users, items)
        loss = criterion(preds, ratings)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_ratings = [], []

    with torch.no_grad():
        for users, items, ratings in test_loader:
            users, items, ratings = users.to(device), items.to(device), ratings.to(device)
            preds = model(users, items)
            loss = criterion(preds, ratings)
            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_ratings.extend(ratings.cpu().numpy())

    rmse = np.sqrt(np.mean((np.array(all_preds) - np.array(all_ratings)) ** 2))
    mae = np.mean(np.abs(np.array(all_preds) - np.array(all_ratings)))
    return total_loss / len(test_loader), rmse, mae


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Neural Recommendation Engine")
    parser.add_argument("--model", choices=["gmf", "mlp", "neumf"], default="neumf")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")
    print(f"📦 Model: {args.model.upper()}")

    # Generate synthetic data for demo (replace with MovieLens loading)
    np.random.seed(42)
    n_users, n_items = 1000, 500
    n_ratings = 50000
    users = np.random.randint(0, n_users, n_ratings)
    items = np.random.randint(0, n_items, n_ratings)
    ratings = np.random.uniform(1, 5, n_ratings).astype(np.float32)

    # Train/test split
    train_idx, test_idx = train_test_split(range(n_ratings), test_size=0.2, random_state=42)
    train_dataset = RatingDataset(users[train_idx], items[train_idx], ratings[train_idx])
    test_dataset = RatingDataset(users[test_idx], items[test_idx], ratings[test_idx])
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    # Build model
    models = {
        "gmf": GMF(n_users, n_items, args.embedding_dim),
        "mlp": MLP(n_users, n_items, args.embedding_dim),
        "neumf": NeuMF(n_users, n_items, args.embedding_dim),
    }
    model = models[args.model].to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"📊 Parameters: {params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = nn.MSELoss()

    best_rmse = float("inf")
    for epoch in range(args.epochs):
        train_loss = train(model, train_loader, optimizer, criterion, device)
        val_loss, rmse, mae = evaluate(model, test_loader, criterion, device)
        print(f"Epoch [{epoch+1:2d}/{args.epochs}] | Train: {train_loss:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            torch.save(model.state_dict(), "best_model.pt")

    print(f"\n🏆 Best RMSE: {best_rmse:.4f}")


if __name__ == "__main__":
    main()
