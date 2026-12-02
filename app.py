import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
BLUE = "#7488D8"
ORANGE = "#EB965B"

LABELS = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "CNG": "Сжатый природный газ",
    "LPG": "Сжиженный газ",
    "Individual": "Частное лицо",
    "Dealer": "Дилер",
    "Trustmark Dealer": "Сертифицированный дилер",
    "Manual": "Механическая",
    "Automatic": "Автоматическая",
    "First Owner": "Первый",
    "Second Owner": "Второй",
    "Third Owner": "Третий",
    "Fourth & Above Owner": "Четвертый или следующий",
    "Test Drive Car": "Машина для тест-драйва",
}


@st.cache_data
def training_data():
    raw = pd.read_csv(ROOT / "data" / "cars_train.csv")
    return raw.drop_duplicates(subset=raw.columns.drop("selling_price")).reset_index(drop=True)


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


def spaced(value):
    return f"{value:,.0f}".replace(",", " ")


def choose(label, column):
    options = data[column].drop_duplicates().tolist()
    return st.selectbox(label, options, format_func=LABELS.get)


def check_specs(cars):
    number = r"\d+(?:\.\d+)?"
    units = {"mileage": "kmpl|km/kg", "engine": "cc", "max_power": "bhp"}
    for col, unit in units.items():
        value = cars[col].astype("string").str.strip().str.lower()
        valid = value.str.fullmatch(rf"{number}\s*(?:{unit})?")
        if col == "max_power":
            valid = valid | value.eq("bhp")
        if col == "engine":
            valid = valid & ~value.str.fullmatch(r"0+(?:\.0+)?\s*(?:cc)?")
        if (value.notna() & ~valid).any():
            raise ValueError(f"Проверь значение и единицы в колонке {col}.")

    value = cars["torque"].astype("string").str.lower().str.strip()
    value = value.str.replace(r"(?<=\d),(?=\d{3}(?:\D|$))", "", regex=True)
    moment = rf"{number}\s*(?:nm|kgm)?\s*(?:\({number}\s*(?:kgm)?\))?"
    speed = rf"{number}\s*(?:(?:\+/-|~|-)\s*{number})?\s*(?:rpm|\((?:nm|kgm)@\s*rpm\))?"
    valid = value.str.fullmatch(rf"{moment}\s*(?:(?:@|at|/)\s*{speed})?")
    zero_moment = pd.to_numeric(value.str.extract(rf"^({number})", expand=False)).eq(0)
    if (value.notna() & (~valid | zero_moment)).any():
        raise ValueError("Проверь torque. Например, 190Nm@ 2000rpm или 190Nm.")


def predict_rows(frame):
    missing = features.difference(frame.columns, sort=False)
    if len(missing):
        raise ValueError("Добавь колонки " + ", ".join(missing))
    if frame.empty:
        raise ValueError("В файле есть заголовок, но нет ни одной машины.")
    cars = frame.loc[:, features].copy()
    if cars["name"].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("В колонке name должно быть название каждой машины.")
    cars["name"] = cars["name"].astype(str)
    for col in ["year", "km_driven", "seats"]:
        values = pd.to_numeric(cars[col], errors="coerce")
        invalid = values.isna() & (cars[col].notna() if col == "seats" else True)
        if invalid.any() or values.dropna().mod(1).ne(0).any():
            raise ValueError(f"В колонке {col} ожидаются целые числа.")
        if (values < (0 if col == "km_driven" else 1)).any():
            raise ValueError(f"Проверь значения в колонке {col}.")
        cars[col] = values
    check_specs(cars)
    estimates = model.predict(cars)
    if not np.isfinite(estimates).all():
        raise ValueError("Проверь диапазон числовых значений. Модель вернула бесконечный прогноз.")
    return estimates


def single_prediction():
    with st.form("one_car"):
        name = st.text_input("Марка, модель и комплектация", value="Maruti Swift Dzire VDI")
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1900, 2100, 2014)
            distance = st.number_input("Пробег, км", min_value=0, value=145500, step=1000)
            fuel = choose("Топливо", "fuel")
            seller = choose("Продавец", "seller_type")
            transmission = choose("Коробка передач", "transmission")
            owner = choose("Владелец по счету", "owner")
        with right:
            seats = st.number_input("Число мест", min_value=1, value=5)
            mileage = st.number_input("Экономичность, км/л (для газа км/кг)", min_value=0.1, value=23.4)
            engine = st.number_input("Объем двигателя, см³", min_value=1, value=1248)
            power = st.number_input("Мощность, bhp", min_value=0.1, value=74.0)
            torque = st.number_input("Крутящий момент, Н·м", min_value=0.1, value=190.0)
            rpm = st.number_input("Обороты при максимальном моменте, об/мин", min_value=1, value=2000)
        submit = st.form_submit_button("Рассчитать цену", type="primary")
    if submit:
        row = dict(name=name, year=year, km_driven=distance, fuel=fuel, seller_type=seller,
                   transmission=transmission, owner=owner, seats=seats, mileage=mileage,
                   engine=engine, max_power=power, torque=f"{torque}Nm@ {rpm}rpm")
        try:
            price = predict_rows(pd.DataFrame([row]))[0]
        except ValueError as error:
            st.error(str(error))
        else:
            st.metric("Прогноз цены в рупиях", spaced(price))
            if year < data.year.min() or year > data.year.max():
                st.caption("Этот год выпуска выходит за пределы обучающей выборки.")
            if price <= 0:
                st.warning("Модель дала неположительную цену. Такой прогноз непригоден для оценки.")


def csv_prediction():
    st.write("Одна строка на машину. Формат файла CSV, кодировка UTF-8, разделитель запятая.")
    st.caption("Неизвестные технические характеристики можно оставить пустыми. "
               "Модель заполнит их медианами обучающей выборки. Нулевая мощность и нулевая "
               "экономичность тоже считаются пропусками. Для незнакомой марки или семейства "
               "модели отдельного коэффициента нет.")
    sample = data.loc[:2, features]
    st.download_button("Скачать пример CSV", sample.to_csv(index=False).encode("utf-8-sig"),
                       file_name="cars_example.csv", mime="text/csv")
    upload = st.file_uploader("Таблица с автомобилями", type="csv")
    if upload is None:
        return
    try:
        table = pd.read_csv(upload)
        table["predicted_price_inr"] = predict_rows(table).round(2)
    except (ValueError, UnicodeError) as error:
        st.error(f"Не удалось обработать файл. {error}")
        return
    st.dataframe(table, hide_index=True)
    st.download_button("Скачать прогнозы", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="car_prices.csv", mime="text/csv")


def explore():
    fuels = data.fuel.drop_duplicates().tolist()
    st.caption("Показаны объявления из обучающей выборки. При совпадении всех характеристик оставлено первое объявление.")
    option = st.selectbox("Вид топлива", ["Все"] + fuels,
                          format_func=lambda value: LABELS.get(value, value))
    sample = data if option == "Все" else data[data.fuel == option]
    left, middle, right = st.columns(3)
    left.metric("Объявлений", spaced(len(sample)))
    middle.metric("Медианная цена в рупиях", spaced(sample.selling_price.median()))
    right.metric("Медианный пробег, км", spaced(sample.km_driven.median()))

    st.subheader("Распределение цен")
    bins = np.geomspace(data.selling_price.min(), data.selling_price.max(), 28)
    counts, edges = np.histogram(sample.selling_price, bins=bins)
    hist = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
    bars = alt.Chart(hist).mark_rect(color=BLUE).encode(
        x=alt.X("start:Q", title="Цена в рупиях (логарифмическая шкала)", scale=alt.Scale(type="log"),
                axis=alt.Axis(format="~s")),
        x2="end:Q", y=alt.Y("count:Q", title="Объявлений"), y2=alt.Y2(datum=0),
        tooltip=[alt.Tooltip("start:Q", title="Нижняя граница в рупиях", format=",.0f"),
                 alt.Tooltip("end:Q", title="Верхняя граница в рупиях", format=",.0f"),
                 alt.Tooltip("count:Q", title="Объявлений")])
    st.altair_chart(bars.properties(height=260), width="stretch")

    st.subheader("Цена по году выпуска")
    by_year = sample.groupby("year").selling_price
    yearly = by_year.agg(["median", "size"]).assign(q25=by_year.quantile(.25),
                                                    q75=by_year.quantile(.75)).reset_index()
    base = alt.Chart(yearly).encode(x=alt.X("year:Q", title="Год выпуска",
                                            scale=alt.Scale(zero=False), axis=alt.Axis(format="d")))
    band = base.mark_area(color=BLUE, opacity=.18).encode(y=alt.Y("q25:Q", title="Цена в рупиях"),
                                                          y2="q75:Q")
    line = base.mark_line(color=BLUE, point=True).encode(
        y=alt.Y("median:Q", title="Цена в рупиях", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("year:Q", title="Год", format="d"),
                 alt.Tooltip("median:Q", title="Медиана в рупиях", format=",.0f"),
                 alt.Tooltip("size:Q", title="Объявлений")])
    st.altair_chart((band + line).properties(height=260), width="stretch")
    st.caption("Линия показывает медианную цену, полоса охватывает центральные 50% цен. "
               "Число объявлений за год видно при наведении на точку.")


def coefficients():
    prep = model.named_steps["prep"]
    target_model = model.named_steps["ridge"]
    ridge = getattr(target_model, "regressor_", target_model)
    weights = pd.Series(ridge.coef_, index=prep.get_feature_names_out(), name="weight")
    top = st.slider("Число признаков с наибольшим весом по модулю", 5, min(30, len(weights)), 12)
    visible = weights.loc[weights.abs().nlargest(top).index].rename_axis("feature").reset_index()
    chart = alt.Chart(visible).mark_bar().encode(
        x=alt.X("weight:Q", title="Коэффициент"),
        y=alt.Y("feature:N", sort=visible.feature.tolist(), title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.condition(alt.datum.weight >= 0, alt.value(BLUE), alt.value(ORANGE)),
        tooltip=[alt.Tooltip("feature:N", title="Признак"),
                 alt.Tooltip("weight:Q", title="Коэффициент", format=",.4f")])
    st.altair_chart(chart.properties(height=top * 25), width="stretch")
    if hasattr(target_model, "regressor_"):
        st.caption("Модель обучена на log(1 + цена). При положительном коэффициенте рост признака "
                   "повышает прогноз, при отрицательном снижает. Остальные признаки в таком сравнении фиксированы.")
    st.caption("Для числового признака шаг равен одному стандартному отклонению в обучающей выборке. "
               "У категории коэффициент показывает отличие от базовой категории. Если в форме изменить мощность "
               "двигателя, изменится и мощность на литр. Модель учтет связанные признаки вместе.")


st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")
data = training_data()
features = data.columns.drop("selling_price")
model = load_model()

st.title("Цена подержанного автомобиля")
st.caption(f"Объявления из Индии. Цены в рупиях. Годы выпуска с {data.year.min()} по {data.year.max()}.")
single, batch, eda, weights_tab = st.tabs(["Одна машина", "Прогноз по CSV", "Данные", "Веса модели"])
with single:
    single_prediction()
with batch:
    csv_prediction()
with eda:
    explore()
with weights_tab:
    coefficients()
