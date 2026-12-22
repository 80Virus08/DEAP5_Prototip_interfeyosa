from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fraud_model.pth"
PREPROCESSING_PATH = MODELS_DIR / "preprocessing.pkl"

EXPECTED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.set_page_config(
    page_title="Антифрод: проверка транзакций",
    layout="wide",
)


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


@st.cache_resource
def load_artifacts(model_path: Path, preprocessing_path: Path):
    if not model_path.exists() or not preprocessing_path.exists():
        st.error(
            "Артефакты модели не найдены. Сначала обучите модель командой "
            "`python src/train_model.py` — должны появиться "
            "`src/models/fraud_model.pth` и `src/models/preprocessing.pkl`."
        )
        st.stop()

    preprocessing = joblib.load(preprocessing_path)
    scaler = preprocessing["scaler"]
    features = list(preprocessing["features"])

    model = Net(input_dim=len(features))
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, scaler, features


def predict_proba(model: nn.Module, scaler, values) -> np.ndarray:
    X = np.asarray(values, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.softmax(logits, dim=1).numpy()
    return probabilities


def predict_single(model: nn.Module, scaler, values: list[float]) -> tuple[int, float, float]:
    probabilities = predict_proba(model, scaler, values)[0]
    predicted_class = int(np.argmax(probabilities))
    return predicted_class, float(probabilities[0]), float(probabilities[1])


def render_single_result(probabilities: list[float], threshold: float) -> None:
    p_normal, p_fraud = probabilities
    predicted_class = 1 if p_fraud >= threshold else 0
    confidence = p_fraud if predicted_class == 1 else p_normal

    if predicted_class == 1:
        st.error(f"Обнаружено мошенничество: вероятность {p_fraud * 100:.2f}%")
    else:
        st.success(f"Транзакция нормальная: вероятность {p_normal * 100:.2f}%")

    st.metric("Уверенность модели", f"{confidence * 100:.2f}%")
    st.caption(
        f"Решение принято при пороге {threshold:.2f}; вероятность мошенничества — {p_fraud:.4f}."
    )
    with st.expander("Обе вероятности модели"):
        st.write(f"Нормальная транзакция (класс 0): **{p_normal:.4f}**")
        st.write(f"Мошенничество (класс 1): **{p_fraud:.4f}**")


st.title("Проверка транзакций на мошенничество")
st.markdown(
    "Прототип интерфейса для аналитиков антифрод-отдела: введите параметры одной операции или "
    "загрузите CSV-выгрузку, чтобы модель оценила риск мошенничества и показала вероятности. "
    "Модель обучена на датасете Credit Card Fraud Detection с экстремальным дисбалансом классов."
)

model, scaler, features = load_artifacts(MODEL_PATH, PREPROCESSING_PATH)

if features != EXPECTED_FEATURES:
    st.warning(
        "Порядок признаков в preprocessing.pkl отличается от ожидаемого. "
        "Проверьте контракт признаков и переобучите модель."
    )

for state_key, default_value in {
    "single_probabilities": None,
    "single_fraud_probability": None,
    "batch_probabilities": None,
    "batch_file_key": None,
    "batch_has_labels": False,
    "batch_true": None,
}.items():
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value

with st.sidebar:
    st.header("Настройки")
    threshold = st.slider(
        "Порог классификации",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        key="threshold",
    )
    st.caption(f"Текущий порог: {threshold:.2f}")

tab_single, tab_batch, tab_about = st.tabs(
    ["Одиночное предсказание", "Пакетный режим", "О системе"]
)

with tab_single:
    st.header("Одиночное предсказание")
    st.markdown(
        "Введите параметры одной транзакции. Поля расположены в порядке колонок датасета: "
        "`Time`, затем `V1`–`V28`, затем `Amount`."
    )

    input_values: dict[str, float | int] = {}
    with st.expander("Параметры транзакции: 30 признаков", expanded=True):
        columns = st.columns(4)
        for index, feature in enumerate(features):
            with columns[index % 4]:
                if feature == "Time":
                    input_values[feature] = st.number_input(
                        "Time",
                        min_value=0,
                        value=0,
                        step=1,
                        format="%d",
                        key="input_Time",
                        help="Секунды от первой транзакции выборки",
                    )
                elif feature == "Amount":
                    input_values[feature] = st.number_input(
                        "Amount",
                        min_value=0.0,
                        value=0.0,
                        step=10.0,
                        format="%.2f",
                        key="input_Amount",
                        help="Сумма транзакции",
                    )
                else:
                    input_values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        step=0.01,
                        format="%.2f",
                        key=f"input_{feature}",
                        help=f"Признак {feature} (компонента PCA)",
                    )

    values = [float(input_values[f]) for f in features]
    st.write(f"Собрано параметров: **{len(values)}**")
    st.write("Первые три значения:", values[:3])

    if st.button("Сделать предсказание", type="primary", key="btn_predict_single"):
        predicted_class, p_normal, p_fraud = predict_single(model, scaler, values)
        st.session_state["single_probabilities"] = [p_normal, p_fraud]
        st.session_state["single_fraud_probability"] = p_fraud
        st.session_state["single_argmax_class"] = predicted_class

    stored_single = st.session_state.get("single_probabilities")
    if stored_single is not None:
        render_single_result(stored_single, threshold)

with tab_batch:
    st.header("Пакетный режим")
    st.markdown(
        "Загрузите CSV с колонками `Time`, `V1`–`V28`, `Amount`. "
        "Если в файле есть реальная метка `Class`, дополнительно построим ROC-кривую и AUC."
    )
    uploaded_file = st.file_uploader("CSV-файл с транзакциями", type=["csv"], key="batch_uploader")

    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("batch_file_key") != file_key:
            st.session_state["batch_file_key"] = file_key
            st.session_state["batch_probabilities"] = None
            st.session_state["batch_has_labels"] = False
            st.session_state["batch_true"] = None

        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Не удалось прочитать CSV: {exc}")
            df = None

        if df is not None:
            st.markdown("**Первые пять строк файла:**")
            st.dataframe(df.head(), width="stretch")
            st.write(f"Всего транзакций в файле: **{len(df)}**")

            missing_features = [column for column in features if column not in df.columns]
            if missing_features:
                st.error(f"В файле не хватает обязательных признаков: {missing_features}")
            else:
                if st.button("Применить модель", type="primary", key="btn_batch_predict"):
                    if len(df) == 0:
                        st.warning("Файл пуст — нечего обрабатывать.")
                    else:
                        with st.spinner("Модель обрабатывает транзакции..."):
                            probabilities = predict_proba(
                                model, scaler, df[features].to_numpy(dtype=np.float32)
                            )
                            st.session_state["batch_probabilities"] = (
                                probabilities[:, 1].astype(float).tolist()
                            )
                            if "Class" in df.columns:
                                st.session_state["batch_has_labels"] = True
                                st.session_state["batch_true"] = df["Class"].to_numpy()
                            else:
                                st.session_state["batch_has_labels"] = False
                                st.session_state["batch_true"] = None

                stored_batch_probs = st.session_state.get("batch_probabilities")
                if stored_batch_probs is not None and len(stored_batch_probs) == len(df):
                    probabilities_array = np.asarray(stored_batch_probs, dtype=float)
                    predicted_classes = (probabilities_array >= threshold).astype(int)

                    result_df = df.copy()
                    result_df["Predicted_Class"] = predicted_classes
                    result_df["Probability_Fraud"] = probabilities_array

                    fraud_count = int(predicted_classes.sum())
                    fraud_percent = fraud_count / len(result_df) * 100 if len(result_df) else 0.0

                    st.subheader("Результаты пакетного прогона")
                    metric_total, metric_fraud, metric_share = st.columns(3)
                    metric_total.metric("Транзакций обработано", len(result_df))
                    metric_fraud.metric("Предсказано мошеннических", fraud_count)
                    metric_share.metric("Доля мошенничеств", f"{fraud_percent:.2f}%")

                    st.dataframe(result_df, width="stretch", height=420)

                    st.markdown("**Распределение вероятностей мошенничества**")
                    histogram, edges = np.histogram(probabilities_array, bins=20, range=(0.0, 1.0))
                    chart_df = pd.DataFrame(
                        {"Транзакций": histogram},
                        index=[
                            f"{edges[i]:.2f}–{edges[i + 1]:.2f}"
                            for i in range(len(histogram))
                        ],
                    )
                    st.bar_chart(chart_df)

                    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Скачать результаты (CSV)",
                        data=csv_bytes,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                        key="download_batch",
                    )

                    if st.session_state.get("batch_has_labels") and st.session_state.get("batch_true") is not None:
                        true_labels = np.asarray(st.session_state["batch_true"])
                        if len(true_labels) == len(probabilities_array) and len(np.unique(true_labels)) > 1:
                            fpr, tpr, _ = roc_curve(true_labels, probabilities_array)
                            auc = float(roc_auc_score(true_labels, probabilities_array))
                            st.markdown(f"**ROC-кривая и AUC:** `{auc:.4f}`")
                            fig, ax = plt.subplots(figsize=(6.5, 4.2))
                            ax.plot(fpr, tpr, color="#1f77b4", linewidth=2, label=f"ROC-AUC = {auc:.4f}")
                            ax.plot([0, 1], [0, 1], "--", color="gray", label="Случайный классификатор")
                            ax.set_xlabel("False Positive Rate (доля ложных срабатываний)")
                            ax.set_ylabel("True Positive Rate (recall)")
                            ax.set_title("ROC-кривая")
                            ax.legend(loc="lower right")
                            ax.grid(alpha=0.3)
                            st.pyplot(fig)
                            plt.close(fig)
                        else:
                            st.warning(
                                "Колонка Class есть, но в файле представлен только один класс — "
                                "ROC-кривая и AUC не определены."
                            )
                    else:
                        st.info(
                            "В загруженном файле нет колонки Class, поэтому реальные метки отсутствуют. "
                            "ROC-кривую и AUC построить нельзя: в реальном потоке метка о мошенничестве "
                            "становится известна позже. Показываем вероятности и предсказания по порогу."
                        )

with tab_about:
    st.header("О системе")
    st.markdown(
        """
### Что делает система

Веб-приложение проверяет банковские транзакции на мошенничество. Сотрудник антифрод-отдела
может ввести параметры одной операции вручную или загрузить CSV-выгрузку за ночь и получить
предсказания по каждой строке, вероятности мошенничества, график распределения и CSV-файл с
результатами. Порог классификации настраивается в боковой панели: чем он ниже, тем больше
транзакций попадает в подозрительные.

### На каких данных обучена модель

Используется датасет **Credit Card Fraud Detection** (Université Libre de Bruxelles / Worldline):
284 807 анонимизированных транзакций европейских держателей карт за два дня. Каждая строка
описана 30 признаками: `Time` — секунды от начала выборки, `V1`–`V28` — главные компоненты PCA
(исходные параметры скрыты), `Amount` — сумма транзакции. Целевая метка `Class`: 0 — нормальная
операция, 1 — мошенничество.

### Дисбаланс классов

Мошеннических транзакций в датасете всего **492 из 284 807** — около **0,173%**. Поэтому
accuracy обманчива: константная модель, которая всегда отвечает «норма», получает accuracy
около **99,83%**, но не находит ни одного мошенничества (recall = 0). Мы обучаем MLP с
взвешиванием классов в функции потерь и оцениваем precision, recall, F1 и ROC-AUC для класса
«мошенничество».

### Архитектура и порог

Модель — полносвязная нейросеть: 30 → 64 → 32 → 2 с ReLU и двумя логитами на выходе (без
softmax, softmax применяется при инференсе). Перед подачей признаки стандартизуются
`StandardScaler`, обучённым на train-части. Веса классов в `CrossEntropyLoss` обратно
пропорциональны их частоте. Слайдер порога меняет только правило принятия решения по уже
посчитанной вероятности мошенничества — без повторного прогона модели.
        """
    )

    st.markdown("### Фактура прогона")
    st.markdown(
        """
Обучение шло на стратифицированном разбиении 80/20: 227 845 транзакций в train и 56 962 в
test, доля мошенничества в обеих частях — около 0,17%. На тесте при пороге 0,5 модель
показывает **accuracy 0,9926**, **precision 0,1767**, **recall 0,8980**, **F1 0,2953** и
**ROC-AUC 0,9748**. Она нашла **498 подозрительных транзакций** — это **0,8743%** потока:
доля выше реальной доли мошенничества, потому что модель настроена ловить редкий класс.
Для сравнения, константная модель «всегда норма» даёт accuracy 0,9983, но recall 0.

Слайдер порога позволяет выбрать компромисс: при пороге 0,3 доля срабатываний растёт до
1,18% (precision 0,1306), при пороге 0,7 — снижается до 0,65% (precision 0,2378); recall
на тесте сохраняется на уровне 0,8980, потому что модель уверена в найденных случаях.
Аналитику стоит присматриваться к вероятностям **0,3–0,5**: они дают больше кандидатов на
ручную проверку. Точные метрики и таблица порогов приведены в `src/README.md`.
        """
    )

with st.sidebar:
    st.divider()
    st.subheader("Дашборд")
    stored_batch = st.session_state.get("batch_probabilities")
    if stored_batch is not None and len(stored_batch) > 0:
        batch_array = np.asarray(stored_batch, dtype=float)
        total_processed = int(batch_array.size)
        fraud_predicted = int((batch_array >= threshold).sum())
        fraud_share = fraud_predicted / total_processed * 100
    else:
        total_processed = 0
        fraud_predicted = 0
        fraud_share = 0.0
    st.metric("Всего обработано", total_processed)
    st.metric("Предсказано мошеннических", fraud_predicted)
    st.metric("Доля мошенничеств", f"{fraud_share:.2f}%")
