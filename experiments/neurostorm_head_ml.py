"""NeuroSTORM-style classification head as a sklearn-compatible estimator.

This estimator trains a small torch head directly on frozen embeddings and
exposes fit/predict/predict_proba so it can be used with leave_one_out_by_patient.
"""

from __future__ import annotations

import random
from typing import Optional
from pathlib import Path
import sys
import importlib

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import StandardScaler

# Use the official NeuroSTORM head implementation from the vendored repo
# without leaving global path side effects that can shadow local modules.
def _load_neurostorm_head_modules():
    neurostorm_path = Path(__file__).resolve().parents[1] / "third-party" / "NeuroSTORM_git"
    if not neurostorm_path.exists():
        raise ImportError(f"NeuroSTORM path not found: {neurostorm_path}")

    original_sys_path = list(sys.path)
    try:
        if str(neurostorm_path) not in sys.path:
            sys.path.insert(0, str(neurostorm_path))
        cls_module = importlib.import_module("models.heads.cls_head")
        reg_module = importlib.import_module("models.heads.reg_head")
        return cls_module.cls_head, reg_module.reg_head
    finally:
        sys.path[:] = original_sys_path


cls_head, reg_head = _load_neurostorm_head_modules()


class NeuroStormClfHeadClassifier(BaseEstimator, ClassifierMixin):
    """Trainable torch classifier head for frozen foundational embeddings.

    Supports binary and multiclass classification and returns calibrated class
    probabilities via sigmoid/softmax.
    """

    def __init__(
        self,
        hidden_dim: int = 68,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 16,
        epochs: int = 100,
        random_state: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.verbose = verbose

    def _set_seed(self) -> None:
        seed = 0 if self.random_state is None else int(self.random_state)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _to_numpy(self, X) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        return np.asarray(X, dtype=np.float32)

    def _as_head_input(self, X_scaled: np.ndarray) -> torch.Tensor:
        # cls_head expects (B, C, H, W, D, T). GAP embeddings are (B, C),
        # so we use singleton spatial/temporal dimensions.
        return torch.from_numpy(X_scaled).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    def fit(self, X, y):
        self._set_seed()

        X_np = self._to_numpy(X)
        y_np = np.asarray(y)

        self.classes_, y_idx = np.unique(y_np, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("NeuroStormClfHeadClassifier requires at least 2 classes")

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_np).astype(np.float32)

        X_t = self._as_head_input(X_scaled)
        # cls_head_v1 pools over token dimension and expects num_tokens to match
        # the channel dimension C of the backbone features.
        num_tokens = X_scaled.shape[1]

        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_ = cls_head(
            version='v1',
            num_classes=n_classes,
            num_tokens=num_tokens,
        ).to(self.device_)

        if n_classes == 2:
            y_t = torch.from_numpy(y_idx.astype(np.float32)).unsqueeze(1)
            criterion = nn.BCEWithLogitsLoss()
        else:
            y_t = torch.from_numpy(y_idx.astype(np.int64))
            criterion = nn.CrossEntropyLoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.model_.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.detach().cpu().item())

            if self.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(f"Head epoch {epoch + 1}/{self.epochs} loss={epoch_loss / max(1, len(loader)):.4f}")

        return self

    def predict_proba(self, X):
        X_np = self._to_numpy(X)
        X_scaled = self.scaler_.transform(X_np).astype(np.float32)

        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(self._as_head_input(X_scaled).to(self.device_))
            if len(self.classes_) == 2:
                p1 = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                p0 = 1.0 - p1
                proba = np.column_stack([p0, p1])
            else:
                proba = torch.softmax(logits, dim=1).cpu().numpy()

        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        pred_idx = np.argmax(proba, axis=1)
        return self.classes_[pred_idx]


class NeuroStormRegHeadRegressor(BaseEstimator, RegressorMixin):
    """Trainable torch regression head for frozen foundational embeddings."""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 16,
        epochs: int = 100,
        random_state: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.verbose = verbose

    def _set_seed(self) -> None:
        seed = 0 if self.random_state is None else int(self.random_state)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _to_numpy(self, X) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        return np.asarray(X, dtype=np.float32)

    def _as_head_input(self, X_scaled: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(X_scaled).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    def fit(self, X, y):
        self._set_seed()

        X_np = self._to_numpy(X)
        y_np = np.asarray(y, dtype=np.float32).reshape(-1)

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_np).astype(np.float32)
        X_t = self._as_head_input(X_scaled)

        num_tokens = X_scaled.shape[1]
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_ = reg_head(version=1, num_tokens=num_tokens).to(self.device_)

        y_t = torch.from_numpy(y_np).unsqueeze(1)
        criterion = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.model_.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)

                optimizer.zero_grad(set_to_none=True)
                pred = self.model_(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.detach().cpu().item())

            if self.verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                print(f"Reg head epoch {epoch + 1}/{self.epochs} loss={epoch_loss / max(1, len(loader)):.4f}")

        return self

    def predict(self, X):
        X_np = self._to_numpy(X)
        X_scaled = self.scaler_.transform(X_np).astype(np.float32)

        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(self._as_head_input(X_scaled).to(self.device_)).squeeze(1).cpu().numpy()
        return pred
