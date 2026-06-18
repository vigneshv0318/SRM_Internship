from pathlib import Path
import json
import urllib.request

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "Csv" / "merged_all_cleaned.csv"
OUTPUT = ROOT / "merged_all_cleaned_eda_dashboard.html"
CHARTJS_URL = "https://cdn.jsdelivr.net/npm/chart.js@4.4.9/dist/chart.umd.min.js"


def round_float(value, digits=3):
    if pd.isna(value):
        return None
    return round(float(value), digits)


def fetch_chartjs():
    try:
        with urllib.request.urlopen(CHARTJS_URL, timeout=30) as response:
            return response.read().decode("utf-8")
    except Exception:
        return None


def describe(series):
    return {
        "min": round_float(series.min()),
        "q1": round_float(series.quantile(0.25)),
        "median": round_float(series.median()),
        "mean": round_float(series.mean()),
        "q3": round_float(series.quantile(0.75)),
        "max": round_float(series.max()),
        "std": round_float(series.std()),
    }


def histogram(series, bins=28):
    counts, edges = np.histogram(series.dropna().to_numpy(), bins=bins)
    labels = [f"{edges[i]:.1f} to {edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
    return {"labels": labels, "counts": counts.astype(int).tolist()}


def main():
  df = pd.read_csv(DATASET)
  df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M")
  df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
  df = df.dropna(subset=["Date", "Temp"]).sort_values("Date")

  minute = (
    df.groupby("Date", as_index=False)
    .agg(Temp=("Temp", "mean"), Readings=("Temp", "size"))
    .sort_values("Date")
  )
  daily = (
    minute.set_index("Date")
    .resample("D")
    .agg(Temp=("Temp", "mean"), Readings=("Readings", "sum"))
    .dropna()
    .reset_index()
  )
  daily["MovingAvg7"] = daily["Temp"].rolling(7).mean()

  weekly = minute.copy()
  weekly["Week"] = weekly["Date"].dt.isocalendar().week.astype(int)
  weekly = weekly.groupby("Week", as_index=False).agg(Temp=("Temp", "mean"), Readings=("Readings", "sum"))

  hourly = minute.copy()
  hourly["Hour"] = hourly["Date"].dt.hour
  hourly = hourly.groupby("Hour", as_index=False).agg(Temp=("Temp", "mean"), Readings=("Readings", "sum"))

  # Downsample minute series for a responsive browser chart while preserving the full time span.
  sample_step = max(1, len(minute) // 1200)
  minute_sample = minute.iloc[::sample_step].copy()
  if minute_sample.iloc[-1]["Date"] != minute.iloc[-1]["Date"]:
    minute_sample = pd.concat([minute_sample, minute.tail(1)], ignore_index=True)

  null_counts = df[["Date", "Temp"]].isna().sum()
  duplicate_timestamps = int(df["Date"].duplicated().sum())

  data = {
    "summary": {
      "rawRows": int(len(df)),
      "minuteRows": int(len(minute)),
      "dateMin": df["Date"].min().strftime("%d/%m/%Y %H:%M"),
      "dateMax": df["Date"].max().strftime("%d/%m/%Y %H:%M"),
      "uniqueDays": int(df["Date"].dt.date.nunique()),
      "duplicateTimestamps": duplicate_timestamps,
      "tempMean": round_float(df["Temp"].mean()),
      "tempMin": round_float(df["Temp"].min()),
      "tempMax": round_float(df["Temp"].max()),
      "nullDate": int(null_counts["Date"]),
      "nullTemp": int(null_counts["Temp"]),
    },
    "tempStats": describe(df["Temp"]),
    "minuteTrend": {
      "labels": minute_sample["Date"].dt.strftime("%d/%m/%Y %H:%M").tolist(),
      "temp": minute_sample["Temp"].round(4).tolist(),
    },
    "daily": {
      "labels": daily["Date"].dt.strftime("%d/%m/%Y").tolist(),
      "temp": daily["Temp"].round(4).tolist(),
      "movingAvg7": [None if pd.isna(v) else round(float(v), 4) for v in daily["MovingAvg7"]],
      "readings": daily["Readings"].astype(int).tolist(),
    },
    "weekly": {
      "labels": [f"Week {week}" for week in weekly["Week"].tolist()],
      "temp": weekly["Temp"].round(4).tolist(),
      "readings": weekly["Readings"].astype(int).tolist(),
    },
    "hourly": {
      "labels": [f"{hour:02d}:00" for hour in hourly["Hour"].tolist()],
      "temp": hourly["Temp"].round(4).tolist(),
      "readings": hourly["Readings"].astype(int).tolist(),
    },
    "histogram": histogram(df["Temp"]),
    "xgboostDailyTrend": {
      "image": "Xgboost_daily_trend.png",
      "title": "XGBoost Daily Trend",
      "caption": "Predicted next-day temperature trend generated from the XGBoost forecast output.",
    },
    "xgboostValidationPlot": {
      "image": "../xgboost_outputs/xgboost_test_plot.png",
      "title": "XGBoost Train / Test / Validation",
      "caption": "Model fit across the train, test, and validation splits.",
    },
    "nextHourPrediction": {
      "image": "forecast_2026-04-08_16_17.png",
      "title": "Predicted Next Hour Temperature",
      "caption": "Predicted temperature output for the next hour.",
    },
  }

  chartjs = fetch_chartjs()
  if chartjs:
    chart_script = f"<script>{chartjs}</script>"
  else:
    chart_script = f'<script src="{CHARTJS_URL}"></script>'

  html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SRM Cleaned Dataset EDA Dashboard</title>
  {chart_script}
  <style>
    :root {{
      --bg: #f7f8fb;
      --surface: #ffffff;
      --ink: #1f2937;
      --muted: #6b7280;
      --line: #d9dee8;
      --blue: #2563eb;
      --red: #dc3f5d;
      --green: #178a65;
      --amber: #d97706;
      --violet: #7c3aed;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, Segoe UI, Arial, sans-serif;
    }}
    header {{
      padding: 24px 28px 18px;
      background: #ffffff;
      border-bottom: 1px solid var(--line);
    }}
    h1 {{
      margin: 0;
      font-size: 28px;
      font-weight: 750;
      letter-spacing: 0;
    }}
    .subtitle {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
    }}
    main {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 22px 24px 36px;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-value {{
      margin-top: 8px;
      font-size: 24px;
      font-weight: 760;
    }}
    .kpi-note {{
      margin-top: 5px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.4;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 16px;
      align-items: start;
    }}
    .full {{ grid-column: 1 / -1; }}
    .chart-card {{
      min-height: 390px;
    }}
    .chart-card.tall {{
      min-height: 450px;
    }}
    .section-title {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: start;
      margin-bottom: 10px;
    }}
    h2 {{
      margin: 0;
      font-size: 17px;
      font-weight: 720;
    }}
    .caption {{
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
      max-width: 720px;
    }}
    .chart-wrap {{
      position: relative;
      height: 320px;
      width: 100%;
    }}
    .chart-wrap.short {{ height: 275px; }}
    .chart-wrap.tall {{ height: 365px; }}
    .prediction-figure {{
      margin: 0;
      display: grid;
      gap: 10px;
    }}
    .prediction-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 16px;
    }}
    .prediction-image {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: #f8fafc;
    }}
    .prediction-caption {{
      color: var(--muted);
      font-size: 12px;
      line-height: 1.45;
    }}
    .tables {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 700;
      background: #fbfcfe;
    }}
    .insights {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}
    .insight-title {{
      font-weight: 720;
      margin-bottom: 8px;
    }}
    .insight-text {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    button {{
      border: 1px solid var(--line);
      background: #ffffff;
      color: var(--ink);
      border-radius: 6px;
      padding: 7px 10px;
      cursor: pointer;
      font-size: 13px;
    }}
    button.active {{
      border-color: var(--blue);
      color: var(--blue);
      font-weight: 700;
    }}
    footer {{
      color: var(--muted);
      text-align: center;
      font-size: 12px;
      padding: 0 0 22px;
    }}
    @media (max-width: 1050px) {{
      .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid, .tables, .insights {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 620px) {{
      header {{ padding: 20px 16px 16px; }}
      main {{ padding: 16px 12px 26px; }}
      .kpis {{ grid-template-columns: 1fr; }}
      h1 {{ font-size: 23px; }}
      .chart-wrap, .chart-wrap.tall {{ height: 300px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>SRM Cleaned Dataset EDA Dashboard</h1>
    <div class="subtitle">Interactive Chart.js analysis for <strong>merged_all_cleaned.csv</strong>. The charts summarize raw readings, minute-level aggregation, temperature trends, and distribution patterns, with an XGBoost next-day forecast added at the end.</div>
  </header>
  <main>
    <section class="kpis">
      <div class="card">
        <div class="kpi-label">Cleaned rows</div>
        <div class="kpi-value" id="rawRows"></div>
        <div class="kpi-note">Original cleaned readings used for EDA.</div>
      </div>
      <div class="card">
        <div class="kpi-label">Minute-level rows</div>
        <div class="kpi-value" id="minuteRows"></div>
        <div class="kpi-note">Duplicate minute readings averaged for trend charts.</div>
      </div>
      <div class="card">
        <div class="kpi-label">Temperature range</div>
        <div class="kpi-value" id="tempRange"></div>
        <div class="kpi-note">Minimum to maximum observed temperature.</div>
      </div>
      <div class="card">
        <div class="kpi-label">Date range</div>
        <div class="kpi-value" id="dateDays"></div>
        <div class="kpi-note" id="dateRange"></div>
      </div>
    </section>

    <section class="grid">
      <div class="card chart-card tall full">
        <div class="section-title">
          <div>
            <h2>Minute-Level Temperature Trend</h2>
            <div class="caption">Multiple readings recorded within the same minute are averaged into one point. This shows the sequence that is most useful for time-series modeling.</div>
          </div>
          <div class="toolbar">
            <button class="active" data-range="all">All</button>
            <button data-range="mar">March</button>
            <button data-range="apr">April</button>
          </div>
        </div>
        <div class="chart-wrap tall"><canvas id="minuteTrendChart"></canvas></div>
      </div>

      <div class="card chart-card">
        <div class="section-title">
          <div>
            <h2>Daily Average Temperature</h2>
            <div class="caption">Daily mean temperature with a 7-day moving average to reveal the smoother trend.</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="dailyChart"></canvas></div>
      </div>

      <div class="card chart-card">
        <div class="section-title">
          <div>
            <h2>Weekly Average Temperature</h2>
            <div class="caption">Aggregated weekly averages show broader shifts across the dataset.</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="weeklyChart"></canvas></div>
      </div>

      <div class="card chart-card">
        <div class="section-title">
          <div>
            <h2>Temperature Distribution</h2>
            <div class="caption">Histogram of all cleaned temperature readings.</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="histChart"></canvas></div>
      </div>

      <div class="card chart-card">
        <div class="section-title">
          <div>
            <h2>Average Temperature by Hour</h2>
            <div class="caption">Shows how average temperature changes across recorded hours of the day.</div>
          </div>
        </div>
        <div class="chart-wrap"><canvas id="hourlyChart"></canvas></div>
      </div>

      <div class="card chart-card full">
        <div class="section-title">
          <div>
            <h2>XGBoost Forecast Outputs</h2>
            <div class="caption">Validation, next-hour, and next-day forecast visuals generated from the XGBoost pipeline.</div>
          </div>
        </div>
        <div class="prediction-grid">
          <figure class="prediction-figure">
            <img class="prediction-image" src="{data["xgboostValidationPlot"]["image"]}" alt="{data["xgboostValidationPlot"]["title"]}">
            <figcaption class="prediction-caption">{data["xgboostValidationPlot"]["caption"]}</figcaption>
          </figure>
          <figure class="prediction-figure">
            <img class="prediction-image" src="{data["nextHourPrediction"]["image"]}" alt="{data["nextHourPrediction"]["title"]}">
            <figcaption class="prediction-caption">{data["nextHourPrediction"]["caption"]}</figcaption>
          </figure>
          <figure class="prediction-figure">
            <img class="prediction-image" src="{data["xgboostDailyTrend"]["image"]}" alt="{data["xgboostDailyTrend"]["title"]}">
            <figcaption class="prediction-caption">Predicted next-day output from the XGBoost forecast pipeline.</figcaption>
          </figure>
        </div>
      </div>

      <div class="card full">
        <div class="section-title">
          <div>
            <h2>EDA Summary Tables</h2>
            <div class="caption">Descriptive statistics and final null-value checks from the cleaned dataset.</div>
          </div>
        </div>
        <div class="tables">
          <table>
            <thead><tr><th>Temperature statistic</th><th>Value</th></tr></thead>
            <tbody id="tempStats"></tbody>
          </table>
          <table>
            <thead><tr><th>Data quality statistic</th><th>Value</th></tr></thead>
            <tbody id="qualityStats"></tbody>
          </table>
        </div>
      </div>

      <div class="insights full">
        <div class="card">
          <div class="insight-title">Trend Relationship</div>
          <div class="insight-text">The temperature has repeated cooling-session patterns. Minute-level aggregation reduces repeated timestamp noise and makes the temperature sequence clearer for forecasting.</div>
        </div>
        <div class="card">
          <div class="insight-title">Aggregation Relationship</div>
          <div class="insight-text">The cleaned file contains many repeated timestamps, so one minute often has several readings. Averaging by minute preserves the time pattern while creating one value per time step.</div>
        </div>
        <div class="card">
          <div class="insight-title">Forecast Output</div>
          <div class="insight-text">The XGBoost forecast output is shown as a next-day trend preview so the EDA dashboard also presents a model-based projection alongside the historical summaries.</div>
        </div>
      </div>
    </section>
  </main>
  <footer>Generated from C:\\Users\\vigne\\Desktop\\SRM\\merged_all_cleaned.csv</footer>

  <script>
    const dashboardData = {json.dumps(data)};

    const fmt = new Intl.NumberFormat('en-US');
    const palette = {{
      blue: '#2563eb',
      red: '#dc3f5d',
      green: '#178a65',
      amber: '#d97706',
      violet: '#7c3aed',
      gray: '#6b7280'
    }};

    function setText(id, value) {{
      document.getElementById(id).textContent = value;
    }}

    setText('rawRows', fmt.format(dashboardData.summary.rawRows));
    setText('minuteRows', fmt.format(dashboardData.summary.minuteRows));
    setText('tempRange', `${{dashboardData.summary.tempMin}} to ${{dashboardData.summary.tempMax}}`);
    setText('dateDays', `${{dashboardData.summary.uniqueDays}} days`);
    setText('dateRange', `${{dashboardData.summary.dateMin}} to ${{dashboardData.summary.dateMax}}`);

    Chart.defaults.font.family = 'Inter, Segoe UI, Arial, sans-serif';
    Chart.defaults.color = '#374151';
    Chart.defaults.plugins.tooltip.backgroundColor = '#111827';
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.legend.labels.boxWidth = 14;

    const commonOptions = {{
      responsive: true,
      maintainAspectRatio: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{
        legend: {{ position: 'top' }},
        tooltip: {{ enabled: true }}
      }},
      scales: {{
        x: {{ grid: {{ color: '#eef1f6' }}, ticks: {{ maxTicksLimit: 10 }} }},
        y: {{ grid: {{ color: '#e4e8f0' }} }}
      }}
    }};

    function lineChart(id, labels, datasets, extra = {{}}) {{
      return new Chart(document.getElementById(id), {{
        type: 'line',
        data: {{ labels, datasets }},
        options: {{
          ...commonOptions,
          ...extra,
          plugins: {{ ...commonOptions.plugins, ...(extra.plugins || {{}}) }},
          scales: {{ ...commonOptions.scales, ...(extra.scales || {{}}) }}
        }}
      }});
    }}

    const allMinute = {{
      labels: dashboardData.minuteTrend.labels,
      temp: dashboardData.minuteTrend.temp
    }};

    const minuteChart = lineChart('minuteTrendChart', allMinute.labels, [{{
      label: 'Minute avg temperature',
      data: allMinute.temp,
      borderColor: palette.blue,
      backgroundColor: 'rgba(37, 99, 235, 0.10)',
      pointRadius: 0,
      borderWidth: 2,
      tension: 0.18,
      fill: true
    }}], {{
      scales: {{
        y: {{ title: {{ display: true, text: 'Temperature' }}, grid: {{ color: '#e4e8f0' }} }}
      }}
    }});

    document.querySelectorAll('button[data-range]').forEach(button => {{
      button.addEventListener('click', () => {{
        document.querySelectorAll('button[data-range]').forEach(b => b.classList.remove('active'));
        button.classList.add('active');
        const range = button.dataset.range;
        let labels = allMinute.labels;
        let temp = allMinute.temp;
        if (range === 'mar') {{
          const pairs = labels.map((label, index) => [label, temp[index]]).filter(([label]) => label.includes('/03/2026'));
          labels = pairs.map(pair => pair[0]);
          temp = pairs.map(pair => pair[1]);
        }}
        if (range === 'apr') {{
          const pairs = labels.map((label, index) => [label, temp[index]]).filter(([label]) => label.includes('/04/2026'));
          labels = pairs.map(pair => pair[0]);
          temp = pairs.map(pair => pair[1]);
        }}
        minuteChart.data.labels = labels;
        minuteChart.data.datasets[0].data = temp;
        minuteChart.update();
      }});
    }});

    lineChart('dailyChart', dashboardData.daily.labels, [
      {{
        label: 'Daily average temp',
        data: dashboardData.daily.temp,
        borderColor: palette.blue,
        backgroundColor: 'rgba(37, 99, 235, 0.10)',
        pointRadius: 3,
        borderWidth: 2,
        tension: 0.2
      }},
      {{
        label: '7-day moving average',
        data: dashboardData.daily.movingAvg7,
        borderColor: palette.amber,
        pointRadius: 2,
        borderWidth: 3,
        tension: 0.25
      }}
    ]);

    lineChart('weeklyChart', dashboardData.weekly.labels, [{{
      label: 'Weekly average temp',
      data: dashboardData.weekly.temp,
      borderColor: palette.green,
      backgroundColor: 'rgba(23, 138, 101, 0.10)',
      pointRadius: 5,
      borderWidth: 2,
      tension: 0.15,
      fill: true
    }}]);

    new Chart(document.getElementById('histChart'), {{
      type: 'bar',
      data: {{
        labels: dashboardData.histogram.labels,
        datasets: [{{
          label: 'Reading count',
          data: dashboardData.histogram.counts,
          backgroundColor: 'rgba(220, 63, 93, 0.78)',
          borderColor: palette.red,
          borderWidth: 1
        }}]
      }},
      options: {{
        ...commonOptions,
        scales: {{
          x: {{ grid: {{ display: false }}, ticks: {{ maxRotation: 55, minRotation: 55, autoSkip: true, maxTicksLimit: 12 }} }},
          y: {{ beginAtZero: true, title: {{ display: true, text: 'Count' }}, grid: {{ color: '#e4e8f0' }} }}
        }}
      }}
    }});

    new Chart(document.getElementById('hourlyChart'), {{
      type: 'bar',
      data: {{
        labels: dashboardData.hourly.labels,
        datasets: [{{
          label: 'Average temp by hour',
          data: dashboardData.hourly.temp,
          backgroundColor: 'rgba(124, 58, 237, 0.76)',
          borderColor: palette.violet,
          borderWidth: 1
        }}]
      }},
      options: {{
        ...commonOptions,
        scales: {{
          x: {{ grid: {{ display: false }} }},
          y: {{ title: {{ display: true, text: 'Temperature' }}, grid: {{ color: '#e4e8f0' }} }}
        }}
      }}
    }});

    const statOrder = ['min', 'q1', 'median', 'mean', 'q3', 'max', 'std'];
    const statLabels = {{
      min: 'Minimum',
      q1: '25th percentile',
      median: 'Median',
      mean: 'Mean',
      q3: '75th percentile',
      max: 'Maximum',
      std: 'Standard deviation'
    }};
    document.getElementById('tempStats').innerHTML = statOrder
      .map(key => `<tr><td>${{statLabels[key]}}</td><td>${{dashboardData.tempStats[key]}}</td></tr>`)
      .join('');

    const qualityRows = [
      ['Repeated timestamp rows', fmt.format(dashboardData.summary.duplicateTimestamps)],
      ['Null Date values', dashboardData.summary.nullDate],
      ['Null Temp values', dashboardData.summary.nullTemp]
    ];
    document.getElementById('qualityStats').innerHTML = qualityRows
      .map(([label, value]) => `<tr><td>${{label}}</td><td>${{value}}</td></tr>`)
      .join('');
  </script>
</body>
</html>
"""

  OUTPUT.write_text(html, encoding="utf-8")
  print(f"Dashboard created: {OUTPUT}")
  print(f"Rows: {len(df)}")
  print(f"Minute rows: {len(minute)}")


if __name__ == "__main__":
    main()
