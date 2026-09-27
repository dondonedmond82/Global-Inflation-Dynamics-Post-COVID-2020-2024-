import io
import numpy as np
import pandas as pd
import panel as pn
import plotly.express as px
import plotly.io as pio

# Scikit-Learn for ML baseline
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# PyTorch Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim

# ReportLab imports for generating side-by-side Graph + Text PDF report
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# Initialize Panel extension with Plotly support
pn.extension('plotly', 'tabulator', sizing_mode="stretch_width")

# ---------------------------------------------------------
# 0. RED / GREEN PALETTE (MACRO / INFLATION DASHBOARD STYLE)
#    Green reads as "cooling / benign", red as "overheating /
#    concerning" -- a common convention on inflation dashboards.
#    Categorical charts cycle through a dark green, a red, and
#    a lighter green. The diverging scale (correlation) runs
#    red <-> white <-> green, so negative correlations read red
#    and positive ones read green. The sequential "density"
#    scale (rankings, map intensity) runs white -> light green
#    -> dark green, since those values are a single-direction
#    magnitude rather than a +/- comparison.
# ---------------------------------------------------------
COLOR_BLUE = "#1B7837"    # dark green (primary / accent, "benign")
COLOR_RED = "#B2182B"     # red (secondary, "hot / concerning")
COLOR_GREEN = "#66BD63"   # light green (tertiary)

PALETTE = [COLOR_BLUE, COLOR_RED, COLOR_GREEN]
DIVERGING_SCALE = [COLOR_RED, "#ffffff", COLOR_BLUE]
SEQUENTIAL_SCALE = ["#ffffff", COLOR_GREEN, COLOR_BLUE]

# ---------------------------------------------------------
# 1. DATA LOADING & PREPROCESSING
#    The raw CSV carries repeated (country, date) rows where
#    every macro column is identical except inflation_rate,
#    which is a noisy re-measurement of the same underlying
#    value. We collapse those into one clean monthly row per
#    country (mean inflation_rate) for time series / ML use,
#    while keeping the raw rows around to show measurement
#    spread in the distribution chart.
# ---------------------------------------------------------
NUMERIC_COLS = [
    'inflation_rate', 'interest_rate', 'oil_price', 'gdp_growth',
    'unemployment_rate', 'money_supply_m2', 'exchange_rate_usd',
    'food_price_index', 'supply_chain_index'
]

# Geographic grouping (analogous to "Region" in a World Bank style dashboard)
REGION_MAP = {
    'USA': 'North America', 'CAN': 'North America', 'MEX': 'North America',
    'BRA': 'South America', 'ARG': 'South America',
    'EU': 'Europe', 'GBR': 'Europe', 'RUS': 'Europe', 'TUR': 'Europe',
    'CHN': 'Asia', 'JPN': 'Asia', 'KOR': 'Asia', 'IND': 'Asia',
    'VNM': 'Asia', 'IDN': 'Asia', 'THA': 'Asia', 'PHL': 'Asia',
    'SAU': 'Middle East',
    'ZAF': 'Africa',
    'AUS': 'Oceania',
}

# IMF-style advanced vs. emerging economy classification (analogous to "Income Group")
ECONOMY_CLASS_MAP = {
    'USA': 'Advanced', 'EU': 'Advanced', 'GBR': 'Advanced', 'JPN': 'Advanced',
    'CAN': 'Advanced', 'AUS': 'Advanced', 'KOR': 'Advanced',
    'CHN': 'Emerging', 'IND': 'Emerging', 'BRA': 'Emerging', 'RUS': 'Emerging',
    'MEX': 'Emerging', 'IDN': 'Emerging', 'TUR': 'Emerging', 'SAU': 'Emerging',
    'ARG': 'Emerging', 'THA': 'Emerging', 'PHL': 'Emerging', 'VNM': 'Emerging',
    'ZAF': 'Emerging',
}

# Country codes usable directly by plotly's ISO-3 choropleth (EU is a bloc, not
# a single country, so it is excluded from the map but kept everywhere else).
MAP_ELIGIBLE = [c for c in REGION_MAP if c != 'EU']


@pn.cache
def load_data():
    raw = pd.read_csv('global_inflation_post_covid.csv')
    raw['country'] = raw['country'].astype(str)

    # Clean monthly panel: one row per (country, date)
    agg = {c: 'mean' if c == 'inflation_rate' else 'first' for c in NUMERIC_COLS}
    df = raw.groupby(['country', 'date'], as_index=False).agg(agg)
    df['period'] = pd.to_datetime(df['date'], format='%Y-%m')
    df['year'] = df['period'].dt.year
    df['Region'] = df['country'].map(REGION_MAP)
    df['Economy Classification'] = df['country'].map(ECONOMY_CLASS_MAP)

    # Feature engineering for NLP & text analysis (latest month per country)
    latest = df.sort_values('period').groupby('country').tail(1).set_index('country')
    summary_text = {}
    for country, row in latest.iterrows():
        summary_text[country] = (
            f"Country {country} located in {row['Region']} is classified as "
            f"{row['Economy Classification']} economy. Latest inflation rate: "
            f"{row['inflation_rate']:.2f} percent, interest rate: {row['interest_rate']:.2f} percent, "
            f"unemployment rate: {row['unemployment_rate']:.2f} percent, oil price: ${row['oil_price']:.2f}, "
            f"food price index: {row['food_price_index']:.2f}, supply chain index: {row['supply_chain_index']:.2f}."
        )
    latest = latest.reset_index()
    latest['Country_Summary_Text'] = latest['country'].map(summary_text)

    return raw, df, latest


raw_df, df, df_latest = load_data()

# ---------------------------------------------------------
# 2. WIDGET CONTROLLERS
# ---------------------------------------------------------
region_select = pn.widgets.MultiSelect(
    name='Select Regions',
    options=sorted(df['Region'].dropna().unique().tolist()),
    value=sorted(df['Region'].dropna().unique().tolist())[:3],
    size=7
)

economy_select = pn.widgets.Select(
    name='Filter by Economy Classification',
    options=['All'] + sorted(df['Economy Classification'].dropna().unique().tolist()),
    value='All'
)

metric_select = pn.widgets.Select(
    name='Map / Chart Indicator Variable',
    options=NUMERIC_COLS,
    value='inflation_rate'
)

date_range_slider = pn.widgets.DateRangeSlider(
    name='Date Range',
    start=df['period'].min(), end=df['period'].max(),
    value=(df['period'].min(), df['period'].max())
)

top_n_slider = pn.widgets.IntSlider(
    name='Top N Countries (Horizontal Bar)',
    start=5, end=20, step=1, value=10
)

# Deep Learning Hyperparameters
epochs_slider = pn.widgets.IntSlider(
    name='Deep Learning Epochs',
    start=50, end=500, step=50, value=200
)

lr_select = pn.widgets.Select(
    name='PyTorch Learning Rate',
    options=[0.001, 0.005, 0.01, 0.05],
    value=0.01
)

target_var_select = pn.widgets.Select(
    name='Target Variable (DL & ML)',
    options=NUMERIC_COLS,
    value='inflation_rate'
)


def filter_dataframe(regions, economy, date_range=None):
    filtered = df[df['Region'].isin(regions)]
    if economy != 'All':
        filtered = filtered[filtered['Economy Classification'] == economy]
    if date_range is not None:
        start, end = date_range
        filtered = filtered[(filtered['period'] >= pd.Timestamp(start)) & (filtered['period'] <= pd.Timestamp(end))]
    return filtered


def filter_latest(regions, economy):
    filtered = df_latest[df_latest['Region'].isin(regions)]
    if economy != 'All':
        filtered = filtered[filtered['Economy Classification'] == economy]
    return filtered


# ---------------------------------------------------------
# 3. VISUALIZATION GENERATORS (ALL 9 GRAPH TYPES)
#    Discrete/categorical charts cycle through PALETTE (green
#    /red/light green). Diverging values (correlation) use
#    DIVERGING_SCALE; single-direction intensity/density
#    (rankings, map) uses SEQUENTIAL_SCALE.
# ---------------------------------------------------------

# 1. Pie Chart
@pn.depends(region_select.param.value, economy_select.param.value)
def get_pie_chart(regions, economy):
    filtered = filter_latest(regions, economy)
    counts = filtered['Economy Classification'].value_counts().reset_index()
    fig = px.pie(
        counts, values='count', names='Economy Classification',
        title="1. Advanced vs. Emerging Economy Split (Pie Chart)",
        hole=0.4, color_discrete_sequence=PALETTE
    )
    fig.update_traces(marker=dict(line=dict(color="#ffffff", width=1.5)))
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


# 2. Histogram (uses the raw, un-collapsed rows to show measurement spread)
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_hist_chart(regions, economy, metric, date_range):
    countries = filter_dataframe(regions, economy, date_range)['country'].unique()
    raw_sub = raw_df[raw_df['country'].isin(countries)].copy()
    raw_sub['period'] = pd.to_datetime(raw_sub['date'], format='%Y-%m')
    start, end = date_range
    raw_sub = raw_sub[(raw_sub['period'] >= pd.Timestamp(start)) & (raw_sub['period'] <= pd.Timestamp(end))]
    fig = px.histogram(
        raw_sub, x=metric, nbins=30,
        title=f"2. Distribution of {metric} (Histogram, raw readings)",
        color_discrete_sequence=[COLOR_BLUE], template="plotly_white"
    )
    return fig


# 3. Bar Chart
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_bar_chart(regions, economy, metric, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    avg_df = filtered.groupby('Region')[metric].mean().reset_index()
    fig = px.bar(
        avg_df, x='Region', y=metric,
        title=f"3. Mean {metric} by Region (Bar Chart)",
        color='Region', color_discrete_sequence=PALETTE, template="plotly_white"
    )
    return fig


# 4. Barh Chart (ranked -> sequential density scale)
@pn.depends(region_select.param.value, economy_select.param.value, top_n_slider.param.value,
            metric_select.param.value, date_range_slider.param.value)
def get_barh_chart(regions, economy, top_n, metric, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    ranked = filtered.groupby('country', as_index=False)[metric].mean()
    ranked = ranked.sort_values(metric, ascending=False).head(top_n)
    fig = px.bar(
        ranked, x=metric, y='country', orientation='h',
        title=f"4. Top {top_n} Countries by Mean {metric} (Horizontal Bar)",
        color=metric, color_continuous_scale=SEQUENTIAL_SCALE
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    return fig


# 5. Scatter Plot
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_scatter_plot(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    agg = filtered.groupby(['country', 'Region'], as_index=False).agg(
        inflation_rate=('inflation_rate', 'mean'),
        interest_rate=('interest_rate', 'mean'),
        money_supply_m2=('money_supply_m2', 'mean'),
    )
    fig = px.scatter(
        agg, x='interest_rate', y='inflation_rate',
        size='money_supply_m2', color='Region', color_discrete_sequence=PALETTE,
        hover_name='country',
        title="5. Interest Rate vs. Inflation Rate (Scatter Plot)",
        template="plotly_white"
    )
    return fig


# 6. Heatmap (correlation is +/- -> diverging scale)
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_heatmap(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    corr = filtered[NUMERIC_COLS].corr()
    fig = px.imshow(
        corr, text_auto=".2f",
        title="6. Macro Indicator Correlation Matrix (Heatmap)",
        color_continuous_scale=DIVERGING_SCALE, zmin=-1, zmax=1
    )
    return fig


# 7. Map (Choropleth, single-direction intensity/density -> sequential scale)
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_geo_map(regions, economy, metric, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    filtered = filtered[filtered['country'].isin(MAP_ELIGIBLE)]
    agg = filtered.groupby('country', as_index=False)[metric].mean()
    fig = px.choropleth(
        agg, locations="country",
        color=metric, hover_name="country",
        color_continuous_scale=SEQUENTIAL_SCALE,
        title=f"7. Global Distribution of Mean {metric} (Map, EU aggregate excluded)"
    )
    fig.update_geos(showframe=False, showcoastlines=True, projection_type='natural earth')
    return fig


# 8. Line Chart (Time Series)
@pn.depends(region_select.param.value, metric_select.param.value, date_range_slider.param.value)
def get_line_chart(regions, metric, date_range):
    ts_filtered = filter_dataframe(regions, 'All', date_range)
    avg_ts = ts_filtered.groupby('period')[metric].mean().reset_index()
    fig = px.line(
        avg_ts, x='period', y=metric,
        title=f"8. Historical Trend of {metric} (Line Chart)",
        markers=True, color_discrete_sequence=[COLOR_BLUE], template="plotly_white"
    )
    return fig


# 9. Boxplot
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_boxplot(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    fig = px.box(
        filtered, x='Economy Classification', y='inflation_rate',
        color='Economy Classification', color_discrete_sequence=PALETTE, points="all",
        title="9. Inflation Rate Dispersion by Economy Classification (Boxplot)"
    )
    return fig


# Data Table
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_table(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    stats = filtered[NUMERIC_COLS].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]
    stats = stats.reset_index().rename(columns={'index': 'Indicator', '50%': 'median'})
    return pn.widgets.Tabulator(stats, pagination='remote', page_size=10, height=300)

# ---------------------------------------------------------
# 4. DEEP LEARNING WORKFLOW (PYTORCH MLP NEURAL NETWORK)
# ---------------------------------------------------------
class DeepRegressor(nn.Module):
    def __init__(self, input_dim):
        super(DeepRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


@pn.depends(target_var_select.param.value, epochs_slider.param.value, lr_select.param.value)
def run_dl_pipeline(target_col, epochs, lr):
    ml_df = df[NUMERIC_COLS].dropna()
    X = ml_df.drop(columns=[target_col]).values
    y = ml_df[target_col].values.reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train)
    y_test_s = scaler_y.transform(y_test)

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_s, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32)

    model = DeepRegressor(X_train_s.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        predictions = model(X_train_t)
        loss = criterion(predictions, y_train_t)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test_t).numpy()

    preds = scaler_y.inverse_transform(preds_scaled)
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    loss_df = pd.DataFrame({'Epoch': range(1, epochs + 1), 'MSE Loss': loss_history})
    fig_loss = px.line(
        loss_df, x='Epoch', y='MSE Loss',
        title=f"PyTorch Neural Network Training Loss Curve ({epochs} Epochs, lr={lr})",
        color_discrete_sequence=[COLOR_BLUE], template="plotly_white"
    )

    # Baseline Random Forest for comparison
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train.ravel())
    rf_preds = rf.predict(X_test)
    rf_r2 = r2_score(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))

    dl_card = pn.Column(
        pn.pane.Markdown(f"### 🧠 PyTorch Deep Learning Model Results for Target: `{target_col}`"),
        pn.Row(
            pn.indicators.Number(name='Deep Learning R² Score', value=r2, format='{value:.3f}',
                                  colors=[(1, COLOR_BLUE)]),
            pn.indicators.Number(name='Deep Learning RMSE', value=rmse, format='{value:.3f}',
                                  colors=[(1, COLOR_RED)])
        ),
        pn.pane.Plotly(fig_loss),
        pn.pane.Markdown(
            f"**Random Forest baseline** (same train/test split): R² = {rf_r2:.3f}, RMSE = {rf_rmse:.3f}"
        )
    )
    return dl_card

# ---------------------------------------------------------
# 5. NLP WORKFLOW
# ---------------------------------------------------------
nlp_country_select = pn.widgets.Select(
    name='Select Country for Synthetic RAG / Prompt Context',
    options=sorted(df_latest['country'].dropna().unique().tolist())
)

prompt_input = pn.widgets.TextAreaInput(
    name='LLM User Query Prompt',
    value="Summarize the current macroeconomic and inflation outlook for this country based on the retrieved context.",
    height=80
)

nlp_run_btn = pn.widgets.Button(name='Run LLM / RAG Pipeline', button_type='primary')


@pn.depends(nlp_country_select.param.value, nlp_run_btn.param.clicks)
def run_nlp_llm_workflow(country_name, clicks):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df_latest['Country_Summary_Text'])

    country_row = df_latest[df_latest['country'] == country_name].iloc[0]
    retrieved_context = country_row['Country_Summary_Text']

    feature_names = np.array(tfidf.get_feature_names_out())
    doc_idx = country_row.name
    row_weights = tfidf_matrix[doc_idx].toarray().flatten()
    top_indices = row_weights.argsort()[-5:][::-1]
    top_keywords = ", ".join(feature_names[top_indices])

    simulated_llm_response = (
        f"**[Simulated LLM Agent Response via Context Augmented Prompting]**\n\n"
        f"**Target Entity:** {country_name}\n"
        f"**Context Vectors / Keywords:** `{top_keywords}`\n\n"
        f"**Analysis:**\n"
        f"{country_name} is located in the **{country_row['Region']}** region with an "
        f"**{country_row['Economy Classification']}** economy classification. Latest reading shows "
        f"inflation at **{country_row['inflation_rate']:.2f}%** against a policy interest rate of "
        f"**{country_row['interest_rate']:.2f}%**, with unemployment at **{country_row['unemployment_rate']:.2f}%**."
    )

    return pn.Column(
        pn.pane.Markdown("#### 🔍 1. Retrieved Document Context (Vector DB / RAG)"),
        pn.pane.Alert(retrieved_context, alert_type='primary'),
        pn.pane.Markdown("#### 🤖 2. Generated Response (LLM Engine)"),
        pn.pane.Markdown(simulated_llm_response)
    )

# ---------------------------------------------------------
# 6. PDF GENERATION ENGINE WITH SIDE-BY-SIDE GRAPH + TEXT
# ---------------------------------------------------------
def generate_pdf_report():
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer, pagesize=letter,
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Heading1'], fontSize=18, leading=22,
        textColor=colors.HexColor(COLOR_BLUE), spaceAfter=15
    )
    body_style = ParagraphStyle(
        'BodyText', parent=styles['Normal'], fontSize=9, leading=13,
        textColor=colors.HexColor("#2c2c2c")
    )

    regions, economy, date_range = region_select.value, economy_select.value, date_range_slider.value
    metric, top_n = metric_select.value, top_n_slider.value

    story = [
        Paragraph("Global Post-COVID Inflation Report", title_style),
        Paragraph(
            f"<b>Filter Context:</b> Regions: {', '.join(regions)} | Economy: {economy} | "
            f"Period: {date_range[0]:%Y-%m} to {date_range[1]:%Y-%m}", body_style
        ),
        Spacer(1, 15)
    ]

    items_to_export = [
        (get_pie_chart(regions, economy),
         "<b>1. Pie Chart: Advanced vs. Emerging Split</b><br/><br/>Share of countries in each economy classification within the current filter."),
        (get_hist_chart(regions, economy, metric, date_range),
         f"<b>2. Histogram: {metric} Distribution</b><br/><br/>Frequency distribution of raw {metric} readings across selected countries and period."),
        (get_bar_chart(regions, economy, metric, date_range),
         f"<b>3. Bar Chart: Mean {metric}</b><br/><br/>Compares average {metric} across selected regions."),
        (get_barh_chart(regions, economy, top_n, metric, date_range),
         f"<b>4. Horizontal Bar Chart: Top {top_n} Ranking</b><br/><br/>Countries ranked by mean {metric} over the selected period."),
        (get_scatter_plot(regions, economy, date_range),
         "<b>5. Scatter Plot: Interest vs. Inflation</b><br/><br/>Relationship between policy interest rates and inflation, bubble size = money supply (M2)."),
        (get_heatmap(regions, economy, date_range),
         "<b>6. Heatmap: Indicator Correlations</b><br/><br/>Pairwise correlation coefficients between macroeconomic indicators."),
        (get_geo_map(regions, economy, metric, date_range),
         f"<b>7. Geospatial Map: Global {metric}</b><br/><br/>Choropleth of mean {metric} by country (EU aggregate excluded)."),
        (get_line_chart(regions, metric, date_range),
         f"<b>8. Line Chart: Historical Trend of {metric}</b><br/><br/>Monthly trend of {metric} averaged across selected regions."),
        (get_boxplot(regions, economy, date_range),
         "<b>9. Boxplot: Inflation Dispersion</b><br/><br/>Median, quartiles and spread of inflation rate by economy classification.")
    ]

    table_data = []
    for fig, description in items_to_export:
        img_bytes = pio.to_image(fig, format='png', width=450, height=300, scale=2)
        img_buf = io.BytesIO(img_bytes)
        img = RLImage(img_buf, width=3.3 * inch, height=2.2 * inch)
        text_p = Paragraph(description, body_style)
        table_data.append([img, text_p])

    report_table = Table(table_data, colWidths=[3.5 * inch, 3.5 * inch])
    report_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LINEBELOW', (0, 0), (-1, -1), 0.5, colors.HexColor("#d9d9d9")),
    ]))

    story.append(report_table)
    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer


pdf_download_button = pn.widgets.FileDownload(
    callback=generate_pdf_report,
    filename="Global_Inflation_Report.pdf",
    label="📄 Export Report to PDF",
    button_type="primary",
    sizing_mode="stretch_width"
)

# ---------------------------------------------------------
# 7. PANEL DASHBOARD LAYOUT
# ---------------------------------------------------------
sidebar = pn.Column(
    "## ⚙️ Controls",
    region_select,
    economy_select,
    metric_select,
    date_range_slider,
    top_n_slider,
    pn.layout.Divider(),
    "### 📄 Export Options",
    pdf_download_button,
    pn.layout.Divider(),
    "### 🧠 Deep Learning Parameters",
    target_var_select,
    epochs_slider,
    lr_select,
    width=300
)

tabs = pn.Tabs(
    ("📊 Visual Analytics (9 Plot Types)", pn.Column(
        pn.Row(pn.pane.Plotly(get_pie_chart), pn.pane.Plotly(get_hist_chart)),
        pn.Row(pn.pane.Plotly(get_bar_chart), pn.pane.Plotly(get_barh_chart)),
        pn.Row(pn.pane.Plotly(get_scatter_plot), pn.pane.Plotly(get_heatmap)),
        pn.Row(pn.pane.Plotly(get_geo_map), pn.pane.Plotly(get_line_chart)),
        pn.Row(pn.pane.Plotly(get_boxplot)),
        pn.pane.Markdown("### 📋 Descriptive Statistics Data Table"),
        get_table
    )),
    ("🧠 PyTorch Deep Learning Model", pn.Column(
        run_dl_pipeline
    )),
    ("💬 NLP & Modern LLM RAG Workflow", pn.Column(
        pn.pane.Markdown("### Modern RAG & Text Analytics Pipeline"),
        nlp_country_select,
        prompt_input,
        nlp_run_btn,
        pn.layout.Divider(),
        run_nlp_llm_workflow
    ))
)

template = pn.template.FastListTemplate(
    title="Global Post-COVID Inflation - Data Science, PyTorch Deep Learning & LLM Portal",
    sidebar=[sidebar],
    main=[tabs],
    accent_base_color=COLOR_BLUE,
    header_background=COLOR_BLUE
)

template.servable()
