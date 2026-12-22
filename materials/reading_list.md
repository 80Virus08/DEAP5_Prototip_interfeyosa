# Список материалов для изучения

Ресурсы по Streamlit, дисбалансу классов и инференсу моделей. 

---

## 📘 Streamlit — обязательно

### Официальная документация (главный источник)

- **Streamlit Docs — главная**: https://docs.streamlit.io
  Быстрый старт, базовые концепции.

- **API Reference — все виджеты**: https://docs.streamlit.io/develop/api-reference
  Полный список элементов с примерами. Используй как справочник.

- **Caching overview**: https://docs.streamlit.io/develop/concepts/architecture/caching
  Ключевая страница для Задания 4: разница между `st.cache_data` и `st.cache_resource`, параметры `ttl` и `max_entries`, инвалидация кэша.

- **`st.cache_resource`**: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource
  Детали: «cache_resource act like singletons and can mutate». Важно для понимания, почему модель грузится один раз на всех.

- **Session State**: https://docs.streamlit.io/develop/concepts/architecture/session-state
  Обязательно для Задания 5: как хранить данные между перезапусками скрипта.

- **Advanced concepts**: https://docs.streamlit.io/get-started/fundamentals/advanced-concepts
  Обзор: кэширование, session state, соединения с БД.

### Статьи на русском

- **«Как освоить Streamlit для Data Science»** — https://habr.com/ru/articles/824064/
  Обзор фреймворка с примерами ML-приложений. Свежая (2024), хорошо структурирована.

- **«Превращаем скрипты в красивые инструменты»** — https://habr.com/ru/articles/473196/
  Базовое введение: почему Streamlit, чем отличается от других подходов. Хороша для первого знакомства.

- **«Streamlit. Поиск кратчайшего пути»** — https://habr.com/ru/articles/568836/
  Практика: минимальный путь от скрипта к веб-приложению.

- **«Основы streamlit для работы с текстами на Python»** — https://habr.com/ru/articles/886344/
  Свежая (2025): виджеты, layout, управление состоянием.

### Статьи про ML в Streamlit

- **«Машинное обучение с помощью Streamlit...»** — https://habr.com/ru/companies/otus/articles/712352/
  Как подключать модель к интерфейсу и зачем это бизнес-пользователям. Прямо по теме Задания 4.

- **«Машинное обучение в Streamlit: делаем это понятным для бизнеса»** — https://habr.com/ru/companies/otus/articles/701412/
  Про проектирование UI для нетехнического пользователя — актуально для вкладки «О системе».

---

## ⚖️ Дисбаланс классов

- **«Борьба с дисбалансом классов. Стандартные методы»** — https://habr.com/ru/companies/kozhindev/articles/953158/
  Обзор методов: взвешивание, oversampling, undersampling, SMOTE. Свежая (2025), с примерами кода.

- **«Борьба с несбалансированными данными»** — https://habr.com/ru/companies/otus/articles/769242/
  Почему классические метрики вводят в заблуждение при дисбалансе. Ключевая статья для понимания Задания 3.

- **«Ваша модель показывает 95% accuracy и при этом бесполезна»** — https://habr.com/ru/companies/otus/articles/1034692/
  Precision и Recall: что модель ловит и чем платит. Ровно та ловушка, с которой ты столкнёшься в проекте.

---

## 📊 Метрики классификации

- **«Как и зачем считать сбалансированный precision score»** — https://habr.com/ru/articles/836020/
  Про `balanced accuracy` и взвешенные метрики.

- **«Метрики оценки качества моделей и анализ ошибок»** — https://habr.com/ru/articles/821547/
  Полный обзор метрик классификации, регрессии и кластеризации + confusion matrix.

- **sklearn: Classification metrics** — https://scikit-learn.org/stable/modules/model_evaluation.html
  Официальный справочник: `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `average_precision_score`.

- **sklearn: Precision-Recall кривая** — https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html
  Почему PR-кривая информативнее ROC при дисбалансе. Пример с кодом.

- **sklearn: Common pitfalls** — https://scikit-learn.org/stable/common_pitfalls.html
  Официальное предупреждение: accuracy при дисбалансе бессмысленна.

- **`DummyClassifier`** — https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
  Baseline-модель для честного сравнения (Задание 3, шаг 5).

---

## 💳 Датасет Credit Card Fraud

- **Kaggle: Credit Card Fraud Detection** — https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  Источник данных. Описание: 492 мошенничества из 284 807 транзакций.

- **Статья авторов датасета (ULB / Worldline, IEEE SSCI 2015)** — https://doi.org/10.1109/ssci.2015.33
  Как создавался датасет, почему признаки — PCA-компоненты, работа с вероятностями при undersampling. Английский язык.

- **kagglehub** — https://github.com/Kaggle/kagglehub
  Библиотека загрузки: `dataset_download()` возвращает путь к папке кэша.

---

## 🔥 PyTorch — по мере необходимости

- **Saving and Loading Models** — https://pytorch.org/tutorials/beginner/saving_loading_models.html
  `state_dict`, `torch.save`, `load_state_dict`, `map_location='cpu'`. Основа Заданий 3 и 4.

- **`nn.CrossEntropyLoss`** — https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
  Параметр `weight` — механизм взвешивания классов.

- **`DataLoader`** — https://pytorch.org/docs/stable/data.html
  `batch_size`, `shuffle`, итерация по батчам.

- **Neural Networks tutorial** — https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html
  `nn.Module`, `forward`, цикл обучения. Повторение прошлого проекта.

---

## 🛠 Инженерная практика

- **pathlib** — https://docs.python.org/3/library/pathlib.html
  `Path(__file__).parent` — привязка путей к расположению файла (навык прошлого проекта).

- **joblib** — https://joblib.readthedocs.io/
  Сериализация sklearn-объектов: `dump` / `load`.

---