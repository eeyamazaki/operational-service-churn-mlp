"""Arquitetura MLP em PyTorch e rotina de treino com early stopping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import RANDOM_STATE


class TabularMLP(nn.Module):
    """Rede neural MLP com BatchNorm, ReLU e Dropout para classificação binária tabular."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev = hidden
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna logits com shape ``(batch_size,)``."""
        return self.net(x).squeeze(1)


def count_trainable_params(model: nn.Module) -> int:
    """Retorna o total de parâmetros treináveis de um módulo PyTorch."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: Sequence[int],
    lr: float = 1e-3,
    batch_size: int = 512,
    max_epochs: int = 150,
    patience: int = 15,
    dropout: float = 0.3,
    seed: int = RANDOM_STATE,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Treina ``TabularMLP`` com ``pos_weight``, scheduler e early stopping por AUC-ROC."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.float32)
    x_va = np.asarray(X_val, dtype=np.float32)
    y_va = np.asarray(y_val, dtype=np.float32)

    n_pos = max(float((y_tr == 1).sum()), 1.0)
    n_neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=target_device)

    model = TabularMLP(x_tr.shape[1], hidden_dims, dropout=dropout).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    dataset = TensorDataset(
        torch.from_numpy(x_tr).to(target_device),
        torch.from_numpy(y_tr).to(target_device),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    x_val_t = torch.from_numpy(x_va).to(target_device)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float | int]] = []
    has_both_classes = len(np.unique(y_va)) > 1

    epochs_run = 0
    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            if len(xb) < 2:
                # BatchNorm1d requer ao menos 2 amostras em modo de treino
                continue
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(xb)
        epoch_loss /= max(len(x_tr), 1)

        model.eval()
        with torch.no_grad():
            probs_val = torch.sigmoid(model(x_val_t)).cpu().numpy()

        val_auc = float(roc_auc_score(y_va, probs_val)) if has_both_classes else 0.5
        scheduler.step(1.0 - val_auc)
        history.append({"epoch": epochs_run, "loss": epoch_loss, "val_auc": val_auc})

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probs_val = torch.sigmoid(model(x_val_t)).cpu().numpy()

    return {
        "model": model,
        "auc_roc": float(roc_auc_score(y_va, probs_val)) if has_both_classes else 0.5,
        "avg_prec": float(average_precision_score(y_va, probs_val)) if has_both_classes else 0.0,
        "epochs": epochs_run,
        "history": history,
    }
