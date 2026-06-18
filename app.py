```python
import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_autorefresh import st_autorefresh
import os

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Real-Time Temperature Dashboard",
    page_icon="🌡️",
    layout="wide"
)

# Refresh every 2 seconds
st_autorefresh(interval=2000, key="datarefresh")

# --------------------------------------------------
# LOAD CSV
# --------------------------------------------------

CSV_FILE = "merged_all_cleaned.csv"

@st.cache_data(ttl=2)
def load_data():

    if not os.path.exists(CSV_FILE):
        st.error(f"File not found: {CSV_FILE}")
        st.stop()

    df = pd.read_csv(CSV_FILE)

    # Convert date column
    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    # Remove bad rows
    df = df.dropna(subset=["Date"])

    # Sort by date
    df = df.sort_values("Date")

    return df

df = load_data()

# --------------------------------------------------
# KPIs
# --------------------------------------------------

current_temp = df["Temp"].iloc[-1]
avg_temp = df["Temp"].mean()
max_temp = df["Temp"].max()
min_temp = df["Temp"].min()

st.title("🌡️ Real-Time Temperature Monitoring Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Current Temperature",
    f"{current_temp:.2f}"
)

c2.metric(
    "Average Temperature",
    f"{avg_temp:.2f}"
)

c3.metric(
    "Maximum Temperature",
    f"{max_temp:.2f}"
)

c4.metric(
    "Minimum Temperature",
    f"{min_temp:.2f}"
)

st.divider()

# --------------------------------------------------
# TEMPERATURE TREND
# --------------------------------------------------

st.subheader("📈 Temperature Trend")

fig_temp = px.line(
    df,
    x="Date",
    y="Temp",
    title="Temperature Over Time"
)

fig_temp.update_layout(
    height=450
)

st.plotly_chart(
    fig_temp,
    use_container_width=True
)

# --------------------------------------------------
# DAILY AVERAGE TEMPERATURE
# --------------------------------------------------

st.subheader("📅 Daily Average Temperature")

daily_avg = (
    df.groupby(df["Date"].dt.date)["Temp"]
    .mean()
    .reset_index()
)

daily_avg.columns = [
    "Date",
    "Average Temperature"
]

fig_daily = px.line(
    daily_avg,
    x="Date",
    y="Average Temperature",
    markers=True,
    title="Daily Average Temperature"
)

fig_daily.update_layout(
    height=450
)

st.plotly_chart(
    fig_daily,
    use_container_width=True
)

# --------------------------------------------------
# WEEKLY AVERAGE TEMPERATURE
# --------------------------------------------------

st.subheader("📆 Weekly Average Temperature")

weekly_avg = (
    df.set_index("Date")
      .resample("W")["Temp"]
      .mean()
      .reset_index()
)

fig_weekly = px.line(
    weekly_avg,
    x="Date",
    y="Temp",
    markers=True,
    title="Weekly Average Temperature"
)

fig_weekly.update_layout(
    height=450
)

st.plotly_chart(
    fig_weekly,
    use_container_width=True
)

# --------------------------------------------------
# TEMPERATURE DISTRIBUTION
# --------------------------------------------------

st.subheader("📊 Temperature Distribution")

fig_dist = px.histogram(
    df,
    x="Temp",
    nbins=30,
    title="Temperature Distribution"
)

fig_dist.update_layout(
    height=450
)

st.plotly_chart(
    fig_dist,
    use_container_width=True
)

# --------------------------------------------------
# PRESSURE TREND
# --------------------------------------------------

if "Pressure" in df.columns:

    st.subheader("⚙️ Pressure Trend")

    fig_pressure = px.line(
        df,
        x="Date",
        y="Pressure",
        title="Pressure Over Time"
    )

    fig_pressure.update_layout(
        height=450
    )

    st.plotly_chart(
        fig_pressure,
        use_container_width=True
    )

# --------------------------------------------------
# CORRELATION
# --------------------------------------------------

if "Pressure" in df.columns:

    st.subheader("🔍 Temperature vs Pressure")

    fig_scatter = px.scatter(
        df,
        x="Pressure",
        y="Temp",
        title="Temperature vs Pressure Correlation"
    )

    fig_scatter.update_layout(
        height=450
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

# --------------------------------------------------
# RAW DATA
# --------------------------------------------------

st.subheader("🗂 Latest Records")

st.dataframe(
    df.sort_values(
        "Date",
        ascending=False
    ).head(100),
    use_container_width=True
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Dashboard Information")

st.sidebar.write(
    f"Rows Loaded: {len(df):,}"
)

st.sidebar.write(
    f"Start Date: {df['Date'].min()}"
)

st.sidebar.write(
    f"End Date: {df['Date'].max()}"
)

st.sidebar.success(
    "Auto Refresh: Every 2 seconds"
)
```
