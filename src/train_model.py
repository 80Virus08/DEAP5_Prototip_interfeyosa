from __future__ import annotations

import os
import shutil
from pathlib import Path

import joblib
import kagglehub
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = DATA_DIR / "creditcard.csv"
PREPROCESSING_PATH = MODELS_DIR / "preprocessing.pkl"
MODEL_PATH = MODELS_DIR / "fraud_model.pth"

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
BATCH_SIZE = 256
EPOCHS = 25


class Net(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def ensure_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        print(f"Датасет уже на месте: {DATA_PATH}")
        return DATA_PATH

    print("Скачиваю датасет Credit Card Fraud Detection через kagglehub...")
    cache_dir = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    found = list(cache_dir.rglob("creditcard.csv"))
    if not found:
        raise FileNotFoundError(f"В кэше kagglehub не найден creditcard.csv: {cache_dir}")
    shutil.copy2(found[0], DATA_PATH)
    print(f"Файл скопирован: {found[0]} -> {DATA_PATH}")
    return DATA_PATH


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


def main() -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    csv_path = ensure_dataset()
    df = pd.read_csv(csv_path)

    print("\n=== ДАННЫЕ ===")
    print(f"Форма таблицы: {df.shape}")
    print(f"Пропусков в данных: {int(df.isna().sum().sum())}")

    counts = df["Class"].value_counts().sort_index()
    total = len(df)
    print("Распределение Class:")
    for cls in (0, 1):
        count = int(counts.get(cls, 0))
        print(f"  класс {cls}: {count} ({count / total * 100:.4f}%)")

    missing_features = [f for f in FEATURES if f not in df.columns]
    if missing_features:
        raise ValueError(f"В датасете отсутствуют признаки: {missing_features}")

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["Class"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("\n=== РАЗБИЕНИЕ 80/20 СО СТРАТИФИКАЦИЕЙ ===")
    print(f"train: {len(y_train)} строк, доля класса 1: {y_train.mean() * 100:.4f}%")
    print(f"test:  {len(y_test)} строк, доля класса 1: {y_test.mean() * 100:.4f}%")
    print(f"исходный датасет, доля класса 1: {y.mean() * 100:.4f}%")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "features": FEATURES}, PREPROCESSING_PATH)
    print(f"\nСохранён scaler с признаками: {PREPROCESSING_PATH}")

    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test_scaled, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    train_counts = np.bincount(y_train, minlength=2).astype(np.float64)
    class_weights = len(y_train) / (2.0 * train_counts)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
    print(f"Веса классов (train): {weight_tensor.tolist()}")

    model = Net(input_dim=len(FEATURES))
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\n=== ОБУЧЕНИЕ ===")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
            model.eval()
            all_preds: list[int] = []
            all_true: list[int] = []
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    batch_preds = torch.argmax(model(X_batch), dim=1)
                    all_preds.extend(batch_preds.numpy().tolist())
                    all_true.extend(y_batch.numpy().tolist())
            recall = recall_score(all_true, all_preds, zero_division=0)
            print(
                f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
                f"loss: {epoch_loss / len(train_loader):.4f} | "
                f"recall(test, fraud): {recall:.4f}"
            )

    model.eval()
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            logits = model(X_batch)
            probabilities.append(torch.softmax(logits, dim=1).numpy())
    probs = np.vstack(probabilities)
    fraud_probs = probs[:, 1]
    y_pred = (fraud_probs >= 0.5).astype(int)

    unique_pred, unique_counts = np.unique(y_pred, return_counts=True)
    print("\n=== ПРОВЕРКА КЛАССОВ ===")
    print("Предсказанные классы:", dict(zip(unique_pred.tolist(), unique_counts.tolist())))
    if len(unique_pred) < 2:
        raise RuntimeError("Модель выродилась: предсказывает только один класс")

    metrics = evaluate_predictions(y_test, fraud_probs, threshold=0.5)
    dummy_pred = np.zeros_like(y_test)
    dummy_metrics = {
        "accuracy": accuracy_score(y_test, dummy_pred),
        "precision": precision_score(y_test, dummy_pred, zero_division=0),
        "recall": recall_score(y_test, dummy_pred, zero_division=0),
        "f1": f1_score(y_test, dummy_pred, zero_division=0),
    }

    torch.save(model.state_dict(), MODEL_PATH)

    print("\n=== ИТОГОВЫЕ МЕТРИКИ НА ТЕСТЕ (класс 1 — мошенничество) ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(
        f"Доля предсказанных мошенничеств (порог 0.5): "
        f"{y_pred.mean() * 100:.4f}% ({int(y_pred.sum())} из {len(y_pred)})"
    )

    print("\n=== ПОРОГИ КЛАССИФИКАЦИИ НА ТЕСТЕ ===")
    for thr in (0.1, 0.3, 0.5, 0.7, 0.9):
        preds = (fraud_probs >= thr).astype(int)
        print(
            f"порог {thr:.1f} | precision: {precision_score(y_test, preds, zero_division=0):.4f} | "
            f"recall: {recall_score(y_test, preds, zero_division=0):.4f} | "
            f"доля предсказанных мошенничеств: {preds.mean() * 100:.4f}%"
        )

    print("\n=== СРАВНЕНИЕ С КОНСТАНТНОЙ МОДЕЛЬЮ (всегда класс 0) ===")
    print(f"Accuracy:  {dummy_metrics['accuracy']:.4f}")
    print(f"Precision: {dummy_metrics['precision']:.4f}")
    print(f"Recall:    {dummy_metrics['recall']:.4f}")
    print(f"F1:        {dummy_metrics['f1']:.4f}")
    print(f"\nВеса модели сохранены: {MODEL_PATH}")


if __name__ == "__main__":
    main()
