# PyTorch: шпаргалка для текущего проекта

Основные разделы: тензоры, DataLoader, обучение с `DataLoader`, работа с весами классов, сохранение/загрузка артефактов, инференс в интерфейсе. 

---

## 1. Тензоры из данных

```python
import torch
import numpy as np

# Из numpy-массива
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)   # признаки — float32
y_tensor = torch.tensor(y_values, dtype=torch.long)      # метки — long (int64)!

# Из списка значений — одна запись, форма (1, число_признаков)
values = [0.0, 1.5, 2.0]                     # любое число значений
X_single = torch.tensor([values], dtype=torch.float32)   # форма (1, len(values))

# Проверка формы и типа
print(X_tensor.shape)      # torch.Size([...])
print(X_tensor.dtype)      # torch.float32
```

⚠️ **Метки классификации должны быть `torch.long`.** `float32` в метках даст ошибку в `CrossEntropyLoss`.

---

## 2. DataLoader

```python
from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# Проверка размера батча
for X_batch, y_batch in train_loader:
    print(X_batch.shape, y_batch.shape)
    break   # только первый батч
```

**Почему `shuffle=True` для train и `shuffle=False` для test:**
- train перемешивается, чтобы сеть не запоминала порядок примеров;
- test не перемешивается — порядок не важен, детерминированность упрощает отладку.

**Выбор batch_size при экстремальном дисбалансе** (≈0.17% редкого класса):
- 64 → ожидаемое число редких примеров на батч ≈ 0.11: большинство батчей вообще без них;
- 256 → ≈ 0.44: редкий класс встречается в батчах вдвое чаще.

---

## 3. Архитектура MLP

```python
import torch.nn as nn

class Net(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 32)     # пример: один скрытый
        self.fc2 = nn.Linear(32, 8)             # пример: второй скрытый
        self.fc3 = nn.Linear(8, 2)              # 2 класса, БЕЗ softmax

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)                      # сырые логиты
```

**Почему без softmax на выходе:** `CrossEntropyLoss` применяет его внутри (численно устойчивее). Softmax нужен только при инференсе, когда ты достаёшь вероятности.


---

## 4. Функция потерь с весами классов

```python
import torch

class_weights = ...                # готовый расчёт — один шаг в class_imbalance_guide.md
criterion = nn.CrossEntropyLoss(weight=class_weights)
```


---

## 5. Цикл обучения

```python
model = Net(input_dim=X_train_tensor.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(weight=class_weights)

num_epochs = 25

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()                 # 1. обнулить градиенты
        outputs = model(X_batch)              # 2. forward
        loss = criterion(outputs, y_batch)    # 3. loss
        loss.backward()                       # 4. backward
        optimizer.step()                      # 5. обновление весов
        epoch_loss += loss.item()

    # Оценка каждые 5 эпох
    if (epoch + 1) % 5 == 0:
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                preds = torch.argmax(model(X_batch), dim=1)
                all_preds.extend(preds.numpy())
                all_true.extend(y_batch.numpy())

        recall = recall_score(all_true, all_preds)      # из sklearn.metrics
        print(f"Эпоха {epoch+1}/{num_epochs} | loss: {epoch_loss/len(train_loader):.4f} | recall(test): {recall:.4f}")
```

**Порядок операций в батче критичен:** `zero_grad` → forward → loss → `backward` → `step`. Пропущенный `zero_grad` накапливает градиенты и тихо портит обучение.

---

## 6. Сохранение артефактов

```python
import torch
import joblib

# Веса модели — только state_dict, без архитектуры
torch.save(model.state_dict(), path_to_model)

# Обученная предобработка — словарь с именованными ключами
# (список признаков хранится вместе со scaler, см. credit_card_fraud_guide.md)
joblib.dump({'scaler': scaler, 'features': feature_list}, path_to_preprocessing)
```

⚠️ `state_dict()` хранит **только веса**. При загрузке сначала создаётся модель того же класса и той же конфигурации слоёв, потом `load_state_dict`.

⚠️ Несколько объектов через один `joblib.dump` — одним словарём с именованными ключами. Отдельный `dump` перезапишет файл целиком.

---

## 7. Загрузка артефактов

```python
preprocessing = joblib.load(path_to_preprocessing)
scaler = preprocessing['scaler']
features = preprocessing['features']

model = Net(input_dim=len(features))
model.load_state_dict(torch.load(path_to_model, map_location='cpu', weights_only=True))
model.eval()          # режим инференса: отключает Dropout/BatchNorm
```

`map_location='cpu'` гарантирует загрузку на CPU независимо от того, на каком устройстве модель сохраняли.

---

## 8. Инференс: разбор шагов 

Полная функция предсказания — твоё Задание 4; шпаргалка даёт **типовые шаги**, которые ты соберёшь в функцию сам в функцию сам. Каждая строка ниже — автономный примитив:

```python
# 1. Список значений → массив нужной формы: ОДНА запись = (1, число_признаков)
X = np.array([values], dtype=np.float32)
print(X.shape)                       # убедись: (1, 30) для проекта

# 2. Scale: только transform — параметры уже в сохранённом scaler
X_scaled = scaler.transform(X)       # НЕ fit_transform!
print(X_scaled.shape)

# 3. Массив → тензор float32
X_t = torch.tensor(X_scaled, dtype=torch.float32)

# 4. Прогон без градиентов
with torch.no_grad():
    logits = model(X_t)              # форма (1, 2) — сырые логиты

# 5. Вероятности из логитов
probs = torch.softmax(logits, dim=1).numpy()[0]     # массив из 2 вероятностей
print(probs.sum())                  # ≈ 1.0 — контроль

# 6. Класс: максимальная вероятность... или явный порог
predicted_class = int(np.argmax(probs))
```

Разбор по тексту README: функция должна принимать модель, scaler и список значений, возвращать класс и обе вероятности. Заметь контрольные точки для самопроверки: форма `(1, 30)` до масштабирования, `transform` (не `fit_transform`), `no_grad`, сумма вероятностей ≈ 1.

**Пакетный режим** — те же шаги, но вход — матрица: выбери из DataFrame столбцы признаков в сохранённом порядке, получи форму `(n, 30)`, пункты 2–5 те же. Возвращай классы (`argmax` по строкам) и колонку вероятностей редкого класса.

---

## 9. `model.eval()` и `torch.no_grad()`

|                  | Что делает                     | Зачем                                     |
|------------------|--------------------------------|-------------------------------------------|
| `model.eval()`   | Отключает Dropout/BatchNorm    | Детерминированные предсказания            |
| `torch.no_grad()`| Отключает построение графа вычислений | Экономия памяти и времени          |

Оба обязательны при инференсе. Без `eval()` Dropout случайно отключает нейроны — предсказания становятся недетерминированными: два прогона на одних данных дают разные результаты.

---
