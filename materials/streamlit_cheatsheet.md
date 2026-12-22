# Streamlit: шпаргалка

Справочник по виджетам, layout, кэшированию и `session_state` — всему, что понадобится в проекте.
---

## 1. Запуск и жизненный цикл

### Запуск

```bash
# Из корня репозитория
streamlit run src/app.py

# НЕ так — это запустит скрипт без веб-сервера
python src/app.py
```

Браузер открывается автоматически на `http://localhost:8501`. Если не открылся — зайди вручную.

### Жизненный цикл

```
Пользователь что-то делает (слайдер, кнопка, загрузка файла)
        ↓
Streamlit ПЕРЕЗАПУСКАЕТ app.py сверху вниз
        ↓
Страница перерисовывается с новыми значениями
```

**Следствия:**
- Переменные, созданные в скрипте, **не живут** между перезапусками.
- Порядок строк в коде = порядок элементов на странице.
- Всё, что нужно «помнить», хранится в `st.session_state` или кэше.

### Первые строки приложения

```python
import streamlit as st

# Кастомный заголовок вкладки браузера и широкая раскладка
st.set_page_config(page_title="Моё приложение", page_icon="🛡️", layout="wide")
```

⚠️ `st.set_page_config` должна быть **первым** вызовом Streamlit в скрипте — иначе `StreamlitAPIException`.

---

## 2. Текст и структура страницы

```python
st.title("Заголовок приложения")            # H1
st.header("Раздел")                          # H2
st.subheader("Подраздел")                    # H3
st.markdown("Обычный текст с **жирным**")    # произвольный markdown
st.caption("Мелкая подпись")                 # серый мелкий текст
st.divider()                                 # горизонтальная линия
st.write(obj)                                # универсальный вывод (что угодно)
```

`st.markdown` поддерживает таблицы, списки и код-блоки — удобно для описательной вкладки приложения.

---

## 3. Layout

### Sidebar (боковая панель)

```python
st.sidebar.header("Настройки")
param = st.sidebar.slider("Диапазон", 0.0, 1.0, 0.5, 0.01)
st.sidebar.markdown(f"Текущее значение: **{param:.2f}**")

# Метрики в sidebar
st.sidebar.metric("Показатель", 123)
```

### Колонки

```python
col1, col2, col3 = st.columns(3)          # три равные колонки

with col1:
    a = st.number_input("Первое", value=0.0, step=0.01)
with col2:
    b = st.number_input("Второе", value=0.0, step=0.01)
with col3:
    c = st.number_input("Третье", value=0.0, step=0.01)

# Неравные колонки
left, right = st.columns([2, 1])
```

### Вкладки

```python
tab1, tab2, tab3 = st.tabs(["Форма", "Результаты", "О программе"])

with tab1:
    st.header("Сюда — ввод")

with tab2:
    st.header("Сюда — вывод")

with tab3:
    st.markdown("Сюда — описание")
```

### Раскрывающийся блок

```python
with st.expander("Подробности"):
    st.markdown("Внутри — что угодно")
```

---

## 4. Виджеты ввода

### Слайдер

```python
param = st.slider(
    "Подпись",      # label
    0.0,            # min
    1.0,            # max
    0.5,            # значение по умолчанию
    0.01            # шаг
)
```

### Числовое поле

```python
# Дробное
x = st.number_input("Дробное поле", value=0.0, step=0.01, format="%.2f")

# Целое
n = st.number_input("Целое поле", value=0, step=1)

# С подсказкой при наведении
s = st.number_input("С подсказкой", value=0.0, step=1.0, help="Что это за поле")
```

⚠️ Тип `value` определяет тип поля: `value=0` → целое, `value=0.0` → дробное.

### Кнопка

```python
if st.button("Выполнить"):
    # код внутри выполняется ТОЛЬКО в том прогоне, когда кнопку нажали
    st.success("Готово")
```

⚠️ Кнопка «сбрасывается» при следующем перезапуске скрипта. Если результат должен остаться на экране — сохрани его в `st.session_state`.

### Загрузка файла

```python
uploaded_file = st.file_uploader("Выберите CSV", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.dataframe(df.head())
    st.markdown(f"Строк: {len(df)}")
```

`uploaded_file` — file-like объект, `pd.read_csv` принимает его напрямую.

### Кнопка скачивания

```python
csv_bytes = df_result.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Скачать результаты (CSV)",
    data=csv_bytes,
    file_name="results.csv",
    mime="text/csv"
)
```

---

## 5. Вывод данных и результатов

### Таблицы

```python
st.dataframe(df)                        # интерактивная таблица (сортировка, скролл)
st.dataframe(df.head(20))               # только первые 20 строк
st.dataframe(df, use_container_width=True)
st.table(df)                            # статичная таблица
```

### Метрики

```python
st.metric("Обязательно", "17", delta="+3")
st.metric("Доля", "1.7%")
```

### Графики

```python
# Встроенные (быстро, без matplotlib)
st.bar_chart(series)          # распределение значений по столбцам
st.line_chart(df)             # линии по колонкам

# Matplotlib
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(x_coord, y_coord, label="Кривая")
ax.set_xlabel("Ось X")
ax.set_ylabel("Ось Y")
ax.legend()

st.pyplot(fig)
```

### Сообщения

```python
st.success("✓ Всё гладко")           # зелёное
st.error("⚠️ Проблема")                # красное
st.warning("Внимание")                 # жёлтое
st.info("Пояснение")                   # синее

# Вывести сообщение и остановить скрипт
st.error(f"Не найдено: {path}")
st.info("Запустите сначала: python src/train.py")
st.stop()
```

### Индикатор загрузки

```python
with st.spinner("Обработка..."):
    result = heavy_function(data)
```

---

## 6. Кэширование

### Зачем

Скрипт перезапускается на каждое взаимодействие. Без кэша тяжёлый объект (модель, датасет) загружался бы на каждый клик.

### `@st.cache_resource` — для тяжёлых объектов

```python
@st.cache_resource
def load_heavy_object(path):
    """Загружается ОДИН раз, объект шарится между всеми пользователями."""
    return create_or_load_object(path)

obj = load_heavy_object(some_path)
```

**Что кэшировать:** модели, scaler/encoder, подключения к БД — всё «тяжёлое», что не должно копироваться на каждого пользователя.

### `@st.cache_data` — для данных

```python
@st.cache_data
def load_table(path):
    """Возвращает КОПИЮ данных на каждый вызов."""
    return pd.read_csv(path)
```

**Что кэшировать:** результаты тяжёлых вычислений, загруженные таблицы.

### Отличия

|                      | `cache_resource`                    | `cache_data`                 |
|----------------------|-------------------------------------|------------------------------|
| Возвращает           | сам объект (ссылку)                 | копию объекта                |
| Область              | весь процесс сервера                | весь процесс, но копии       |
| Для                  | модели, соединения, scaler          | DataFrame, результаты        |
| Мутируемость         | можно испортить (общий объект)      | безопасно                    |

### Управление кэшем

```python
load_heavy_object.clear()          # сбросить кэш функции

@st.cache_resource(ttl=3600)       # кэш живёт час
@st.cache_data(max_entries=10)     # хранить не больше 10 результатов
```

⚠️ **Кэш не знает о файлах на диске.** Если заменить файл весов модели, приложение продолжит отдавать старую версию из кэша — нужен `.clear()` или перезапуск сервера.

---

## 7. `st.session_state` — память между кликами

### Что это

Словарь, привязанный к **сессии одного пользователя** (вкладке браузера). Живёт между перезапусками скрипта, но не разделяется между пользователями.

### Базовое использование

```python
# Инициализация (защита от KeyError)
if 'results' not in st.session_state:
    st.session_state.results = None

# Запись
st.session_state.results = some_result
st.session_state.stats = {'total': 100, 'hits': 3}

# Чтение
if st.session_state.results is not None:
    st.metric("Найдено", st.session_state.stats['hits'])
```

---

## 8. Пути к файлам и проверка их существования

```python
from pathlib import Path

BASE_DIR = Path(__file__).parent              # папка, где лежит app.py

artifact_path = BASE_DIR / 'models' / 'artifact.pkl'

if not artifact_path.exists():
    st.error(f"Файл не найден: {artifact_path}")
    st.info("Запустите сначала: python src/train.py")
    st.stop()
```

- `Path(__file__).parent` привязывает путь к расположению `app.py`, а не к папке, из которой запустили команду — скрипт работает из любого места.
- Явная проверка `exists()` перед открытием обязательна: большинство операций чтения не бросают внятную ошибку, а либо создают пустое (SQLite-подобные, `open('w')`), либо падают с traceback, который пользователь не поймёт.

---
