"""
ISL467E Term Project: medical waste forecast for Istanbul and Odayeri capacity
Şevval Elif Kurnaz, Zeynep Özyürek
"""

from base64 import b64encode
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from models import model_errors, test_forecasts

DARK, PURPLE, LIGHT, PINK, GRAY = "#3B2A6B", "#8E7CC3", "#D3C7EC", "#C77DBB", "#9A94A8"
SHARES = [0.15, 0.20, 0.25]
DAY_OPTIONS = [365, 330, 300]

st.set_page_config(page_title="Istanbul Medical Waste", page_icon="♻️", layout="wide")


# ---------- Data ----------
@st.cache_data
def load_data():
    yearly = pd.read_excel("medical_waste_clean.xlsx", sheet_name="yearly", index_col="year")
    districts = pd.read_excel("medical_waste_clean.xlsx", sheet_name="districts")
    forecast = pd.read_excel("forecast_2026_2035.xlsx", index_col="year")
    return yearly, districts, forecast


def first_shortfall(demand, capacity):
    """Return the first year in which demand exceeds capacity and the missing tonnes."""
    over = demand[demand > capacity]
    return None if over.empty else (over.index[0], over.iloc[0] - capacity)


# ---------- Page parts ----------
def add_background():
    """Apply the style sheet and put the background drawing into it."""
    image = b64encode(Path("assets/background.svg").read_bytes()).decode()
    css = Path("assets/style.css").read_text().replace("BACKGROUND_IMAGE", f"data:image/svg+xml;base64,{image}")
    st.html(f"<style>{css}</style>")


def show_capacity(name, demand, capacity):
    """Show one treatment line as a coloured box."""
    shortfall = first_shortfall(demand, capacity)
    if shortfall is None:
        st.success(f"**{name}**  \nEnough for 10 years")
    else:
        st.error(f"**{name}**  \n{shortfall[0]}: short by {shortfall[1]:,.0f} t")


def year_axis():
    return alt.X("year:Q", title=None, axis=alt.Axis(format="d", grid=False), scale=alt.Scale(nice=False))


def forecast_chart(actual, demand, forecast, capacity):
    """Past waste, the forecast with its 90% interval, and total capacity."""
    lines = pd.concat([
        pd.DataFrame({"year": actual.index, "tonnes": actual.values, "series": "Actual"}),
        pd.DataFrame({"year": demand.index, "tonnes": demand.values, "series": "Forecast"}),
        pd.DataFrame({"year": [actual.index[0], demand.index[-1]], "tonnes": capacity, "series": "Total capacity"}),
    ])
    colors = alt.Scale(domain=["Actual", "Forecast", "Total capacity"], range=[DARK, PURPLE, GRAY])
    band = alt.Chart(forecast.reset_index()).mark_area(color=LIGHT, opacity=0.6).encode(
        x=year_axis(), y=alt.Y("lower_90:Q", title="Tonnes"), y2="upper_90:Q")
    line = alt.Chart(lines).mark_line(strokeWidth=3).encode(
        x=year_axis(), y="tonnes:Q",
        color=alt.Color("series:N", scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=["series", alt.Tooltip("year:Q", format="d"), alt.Tooltip("tonnes:Q", format=",.0f")])
    return (band + line).properties(height=380)


def line_chart(demand, capacity):
    """Yearly demand of one treatment line; dark bars are above its capacity."""
    data = pd.DataFrame({"year": demand.index.astype(str), "tonnes": demand.values,
                         "status": np.where(demand > capacity, "Above capacity", "Within capacity")})
    colors = alt.Scale(domain=["Within capacity", "Above capacity"], range=[LIGHT, DARK])
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("year:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("tonnes:Q", title="Tonnes"),
        color=alt.Color("status:N", scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=["year", alt.Tooltip("tonnes:Q", format=",.0f"), "status"])
    limit = alt.Chart(pd.DataFrame({"capacity": [capacity]})).mark_rule(
        color=PINK, strokeWidth=3, strokeDash=[6, 4]).encode(y="capacity:Q")
    return (bars + limit).properties(height=320)


def scenario_table(demand, daily_capacity):
    """First incineration shortfall for every share and number of operating days."""
    table = pd.DataFrame(index=[f"{share:.0%} share" for share in SHARES])
    for days in DAY_OPTIONS:
        results = [first_shortfall(demand * share, daily_capacity * days) for share in SHARES]
        table[f"{days} days"] = ["Enough" if r is None else f"{r[0]}: short by {r[1]:,.0f} t" for r in results]
    return table.style.map(lambda text: f"background-color: {'#F1ECFA' if text == 'Enough' else '#CDBDEE'}")


def district_chart(data):
    """Ten districts with the most waste."""
    return alt.Chart(data.nlargest(10, "tonnes")).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("tonnes:Q", title="Tonnes"), y=alt.Y("district:N", sort="-x", title=None),
        color=alt.Color("side:N", scale=alt.Scale(domain=["European", "Anatolian"], range=[PURPLE, LIGHT]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["district", "side", alt.Tooltip("tonnes:Q", format=",.0f")]).properties(height=380)


def test_chart(series):
    """Actual values and test forecasts, 2020-2025."""
    data = test_forecasts(series).assign(Actual=series).reset_index(names="year")
    data = data.melt("year", var_name="series", value_name="tonnes")
    colors = alt.Scale(domain=["Actual", "ARIMA(0,1,0)", "GM(1,1)", "Last observation"],
                       range=[DARK, PURPLE, PINK, GRAY])
    return alt.Chart(data).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("tonnes:Q", title="Tonnes", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=["series", "year", alt.Tooltip("tonnes:Q", format=",.0f")]).properties(height=340)


# ---------- Inputs ----------
yearly, districts, forecast = load_data()
series = yearly["model_t"]

with st.sidebar:
    st.header("Assumptions")
    increase = st.number_input("Yearly increase (t)", value=float(series.diff().mean()), step=100.0, format="%.0f")
    burn_share = st.slider("Incineration share (%)", 5, 40, 25) / 100
    days = st.slider("Operating days", 250, 365, 365)
    incineration = st.number_input("Incineration capacity (t/day)", min_value=1, value=24)
    sterilisation = st.number_input("Sterilisation capacity (t/day)", min_value=1, value=144)

demand = pd.Series(series.iloc[-1] + increase * np.arange(1, 11), index=forecast.index)
total_capacity = (incineration + sterilisation) * days

# ---------- Page ----------
add_background()
with st.container(key="banner"):
    st.title("Istanbul Medical Waste Forecast")
    st.caption("When will the Odayeri treatment site run out of capacity? Change the assumptions on the left.")

cards = st.columns(4)
cards[0].metric("Waste, 2025", f"{series.iloc[-1]:,.0f} t", border=True, height="stretch")
cards[1].metric("Forecast, 2035", f"{demand.iloc[-1]:,.0f} t",
                f"{demand.iloc[-1] / series.iloc[-1] - 1:+.0%}", delta_color="off", border=True, height="stretch")
cards[2].metric("Capacity used, 2035", f"{demand.iloc[-1] / total_capacity:.0%}", border=True, height="stretch")
cards[3].metric("Max. burn share", f"{min(incineration * days / demand.max(), 1):.1%}", border=True, height="stretch",
                help="With this incineration share or less, the line is enough until 2035.")

st.subheader("Odayeri capacity")
lines = {
    "Total": (demand, total_capacity),
    "Incineration": (demand * burn_share, incineration * days),
    "Sterilisation": (demand * (1 - burn_share), sterilisation * days),
}
for column, (name, (line_demand, capacity)) in zip(st.columns(3), lines.items()):
    with column:
        show_capacity(name, line_demand, capacity)

forecast_tab, capacity_tab, district_tab, model_tab, about_tab = st.tabs(
    ["Forecast", "Capacity", "Districts", "Models", "About"])

with forecast_tab:
    st.altair_chart(forecast_chart(series, demand, forecast, total_capacity), width="stretch")
    st.caption("The shaded area is the 90% interval of the base forecast. It does not change with the yearly increase.")
    table = pd.DataFrame({"Forecast (t)": demand, "90% lower limit (t)": forecast["lower_90"],
                          "90% upper limit (t)": forecast["upper_90"]})
    with st.expander("Show the numbers"):
        st.dataframe(table.style.format("{:,.0f}"), width="stretch")
        st.download_button("Download as CSV", table.round(0).to_csv(), "forecast.csv", "text/csv")

with capacity_tab:
    line = st.segmented_control("Treatment line", list(lines), default="Incineration", required=True)
    st.altair_chart(line_chart(*lines[line]), width="stretch")
    st.caption("The dashed line is the yearly capacity.")
    st.markdown("**First incineration shortfall in nine scenarios**")
    st.table(scenario_table(demand, incineration))

with district_tab:
    year = st.select_slider("Year", sorted(districts["year"].unique()), value=2025)
    selected = districts[districts["year"] == year]
    st.altair_chart(district_chart(selected), width="stretch")
    european = selected.loc[selected["side"] == "European", "tonnes"].sum() / selected["tonnes"].sum()
    st.caption(f"The European side produced {european:.0%} of the waste in {year}.")
    if year == 2021:
        st.info("The 2021 record looks incomplete on the European side, so the models use an interpolated total.")
    if year == 2022:
        st.info("District values come from the portal (36,322 t in total). The models use 31,441 t for 2022.")

with model_tab:
    st.markdown("The models were trained on 2004-2019 and tested on 2020-2025. **Lower errors are better.**")
    st.altair_chart(test_chart(series), width="stretch")
    st.table(model_errors(series).style.format("{:,.1f}").highlight_min(color="#CDBDEE"))
    st.caption("2021 is not tested because its value is interpolated.")

with about_tab:
    st.markdown("""
**Data:** İBB Open Data Portal, 39 districts, 2004-2025. Five problems in the data were corrected.

**Forecast:** ARIMA(0,1,0) with drift adds the average yearly increase to the last value.
The 90% interval comes from 5,000 bootstrap paths.

**Capacity:** Daily capacity multiplied by operating days. İSTAÇ publications give the incineration share as
15%, 20% and 25%. No official number of operating days was found.

**Limits:** There are only 22 yearly values, 2021 is interpolated, and daily or seasonal peaks are not covered.

ISL467E Term Project, Şevval Elif Kurnaz and Zeynep Özyürek
""")
