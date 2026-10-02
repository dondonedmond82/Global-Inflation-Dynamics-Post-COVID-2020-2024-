import io
import numpy as np
import pandas as pd
import panel as pn
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

# Scikit-Learn imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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

# ---------------------------------------------------------
# 0. PALETTE: CENTRAL AFRICAN REPUBLIC FLAG
# ---------------------------------------------------------
# The flag's colors: blue, white, green, yellow (horizontal stripes) and a
# red vertical stripe. Blue, green, yellow and red are the four brand colors;
# white is the neutral background. Blue doubles as the text color.
CAR_BLUE = "#003082"
CAR_GREEN = "#289728"
CAR_YELLOW = "#FFCE00"
CAR_RED = "#D21034"

TEXT = CAR_BLUE          # titles / body text
WHITE = "#FFFFFF"

# Neutrals (not counted as colors)
GREY_BG = "#F2F4F6"      # page background, land on map
GREY_LINE = "#DDE2E7"    # grid lines, table rules

PALETTE = [CAR_BLUE, CAR_GREEN, CAR_YELLOW, CAR_RED]

# 7 regions, 4 colors -> every region gets a unique color + shape combination
# (marker symbol / line dash / bar pattern) so they stay distinguishable.
REGION_COLORS = {
    'North America': CAR_BLUE,
    'South America': CAR_GREEN,
    'Europe': CAR_YELLOW,
    'Asia': CAR_RED,
    'Middle East': CAR_BLUE,
    'Africa': CAR_GREEN,
    'Oceania': CAR_YELLOW,
}
REGION_SYMBOLS = {
    'North America': 'circle', 'South America': 'circle',
    'Europe': 'diamond', 'Asia': 'diamond',
    'Middle East': 'square', 'Africa': 'square',
    'Oceania': 'triangle-up',
}
REGION_DASH = {
    'North America': 'solid', 'South America': 'solid',
    'Europe': 'dash', 'Asia': 'dash',
    'Middle East': 'dot', 'Africa': 'dot',
    'Oceania': 'dashdot',
}
REGION_PATTERNS = {
    'North America': '', 'South America': '',
    'Europe': '/', 'Asia': '/',
    'Middle East': 'x', 'Africa': 'x',
    'Oceania': '.',
}
ECON_COLORS = {'Advanced': CAR_BLUE, 'Emerging': CAR_GREEN}

# Continuous scales built from the flag colors
DIVERGING_SCALE = [CAR_RED, WHITE, CAR_BLUE]
SEQUENTIAL_SCALE = [GREY_BG, CAR_YELLOW, CAR_GREEN, CAR_BLUE]

# Plotly global look: clean white, clean typography and flag-color cycle
_tpl = pio.templates["plotly_white"]
_tpl.layout.colorway = PALETTE
_tpl.layout.font = dict(family="Segoe UI, Helvetica, Arial, sans-serif", color=TEXT, size=12)
_tpl.layout.title = dict(font=dict(size=15, color=TEXT), x=0.02)
pio.templates["car"] = _tpl
pio.templates.default = "car"

# ---------------------------------------------------------
# CSS for the dashboard "chrome"
# ---------------------------------------------------------
CUSTOM_CSS = f"""
body {{ background: {GREY_BG}; }}
.bk-root, .bk-root .bk {{ font-family: 'Segoe UI', Helvetica, Arial, sans-serif; }}

.car-card {{
    background: {WHITE};
    border-radius: 12px;
    border-top: 5px solid {CAR_BLUE};
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
    padding: 6px 10px 10px 10px;
    margin: 8px;
}}
.car-card.c1 {{ border-top-color: {CAR_BLUE}; }}
.car-card.c2 {{ border-top-color: {CAR_GREEN}; }}
.car-card.c3 {{ border-top-color: {CAR_YELLOW}; }}
.car-card.c4 {{ border-top-color: {CAR_RED}; }}
.car-card.c5 {{ border-top-color: {CAR_BLUE}; }}
.car-card.c6 {{ border-top-color: {CAR_GREEN}; }}

.car-banner {{
    background: {CAR_BLUE};
    color: #fff; border-radius: 12px; padding: 18px 24px; margin: 8px;
    box-shadow: 0 3px 12px rgba(0, 0, 0, 0.25);
}}
.car-banner h2 {{ margin: 0 0 4px 0; font-size: 22px; font-weight: 700; color: #fff; }}
.car-banner p {{ margin: 0; font-size: 13px; opacity: 0.92; color: #fff; }}

/* Mini flag strip: 4 horizontal stripes + red vertical stripe */
.flag-strip {{
    position: relative; height: 20px; width: 120px; margin-top: 12px;
    border-radius: 3px; overflow: hidden;
    background: linear-gradient(to bottom,
        {CAR_BLUE} 0%, {CAR_BLUE} 25%,
        {WHITE} 25%, {WHITE} 50%,
        {CAR_GREEN} 50%, {CAR_GREEN} 75%,
        {CAR_YELLOW} 75%, {CAR_YELLOW} 100%);
}}
.flag-strip .red {{
    position: absolute; top: 0; bottom: 0; left: 42%; width: 16%;
    background: {CAR_RED};
}}

.kpi-row {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 8px; }}
.kpi {{
    flex: 1 1 180px; border-radius: 12px; padding: 14px 18px; color: #fff;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.18);
}}
.kpi .lbl {{ font-size: 12px; opacity: 0.92; letter-spacing: .3px; }}
.kpi .val {{ font-size: 28px; font-weight: 700; line-height: 1.2; }}
.kpi .sub {{ font-size: 12px; opacity: 0.9; }}
.k1 {{ background: {CAR_BLUE}; }}
.k2 {{ background: {CAR_GREEN}; }}
.k3 {{ background: {CAR_YELLOW}; color: {TEXT}; }}
.k4 {{ background: {CAR_RED}; }}
.k5 {{ background: {CAR_BLUE}; }}

.sidebar-title {{
    background: {CAR_BLUE}; color: #fff; padding: 8px 12px; border-radius: 8px;
    font-weight: 600; margin-top: 6px;
}}
.sidebar-title.green {{ background: {CAR_GREEN}; }}
.sidebar-title.yellow {{ background: {CAR_YELLOW}; color: {TEXT}; }}
.sidebar-title.red {{ background: {CAR_RED}; }}

.sec-head {{
    padding: 8px 14px; border-radius: 8px; color: #fff; font-weight: 600; margin: 10px 8px 0 8px;
}}
.sec-blue {{ background: {CAR_BLUE}; }}
.sec-green {{ background: {CAR_GREEN}; }}
.sec-yellow {{ background: {CAR_YELLOW}; color: {TEXT}; }}
.sec-red {{ background: {CAR_RED}; }}
"""

# Initialize Panel extension with Plotly support
pn.extension('plotly', 'tabulator', sizing_mode="stretch_width", raw_css=[CUSTOM_CSS])

# ---------------------------------------------------------
# 1. DATA LOADING & PREPROCESSING
# ---------------------------------------------------------
NUMERIC_COLS = [
    'inflation_rate', 'interest_rate', 'oil_price', 'gdp_growth',
    'unemployment_rate', 'money_supply_m2', 'exchange_rate_usd',
    'food_price_index', 'supply_chain_index'
]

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

ECONOMY_CLASS_MAP = {
    'USA': 'Advanced', 'EU': 'Advanced', 'GBR': 'Advanced', 'JPN': 'Advanced',
    'CAN': 'Advanced', 'AUS': 'Advanced', 'KOR': 'Advanced',
    'CHN': 'Emerging', 'IND': 'Emerging', 'BRA': 'Emerging', 'RUS': 'Emerging',
    'MEX': 'Emerging', 'IDN': 'Emerging', 'TUR': 'Emerging', 'SAU': 'Emerging',
    'ARG': 'Emerging', 'THA': 'Emerging', 'PHL': 'Emerging', 'VNM': 'Emerging',
    'ZAF': 'Emerging',
}

MAP_ELIGIBLE = [c for c in REGION_MAP if c != 'EU']


@pn.cache
def load_data():
    raw = pd.read_csv('global_inflation_post_covid.csv')
    raw['country'] = raw['country'].astype(str)

    agg = {c: 'mean' if c == 'inflation_rate' else 'first' for c in NUMERIC_COLS}
    df = raw.groupby(['country', 'date'], as_index=False).agg(agg)
    df['period'] = pd.to_datetime(df['date'], format='%Y-%m')
    df['year'] = df['period'].dt.year
    df['Region'] = df['country'].map(REGION_MAP)
    df['Economy Classification'] = df['country'].map(ECONOMY_CLASS_MAP)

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
    value=sorted(df['Region'].dropna().unique().tolist()),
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
    value=(df['period'].min(), df['period'].max()),
    bar_color=CAR_BLUE
)

top_n_slider = pn.widgets.IntSlider(
    name='Top N Countries (Horizontal Bar)',
    start=5, end=20, step=1, value=10, bar_color=CAR_GREEN
)

poly_degree_slider = pn.widgets.IntSlider(
    name='Polynomial Degree (Plot 5b)',
    start=1, end=5, step=1, value=2, bar_color=CAR_YELLOW
)

epochs_slider = pn.widgets.IntSlider(
    name='Deep Learning Epochs',
    start=50, end=500, step=50, value=200, bar_color=CAR_RED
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


def polish(fig, height=None):
    """Shared figure finishing: transparent background, light grid, tidy legend."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(bgcolor="rgba(255,255,255,0.6)"),
    )
    fig.update_xaxes(gridcolor=GREY_LINE, zerolinecolor=GREY_LINE)
    fig.update_yaxes(gridcolor=GREY_LINE, zerolinecolor=GREY_LINE)
    if height:
        fig.update_layout(height=height)
    return fig


# ---------------------------------------------------------
# 3. VISUALIZATION GENERATORS
# ---------------------------------------------------------

# KPI banner (colorful headline numbers for managers)
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_kpi_cards(regions, economy, metric, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    if filtered.empty:
        return pn.pane.HTML("<div class='kpi-row'><div class='kpi k1'><div class='lbl'>No data</div>"
                            "<div class='val'>-</div></div></div>")
    by_c = filtered.groupby('country')['inflation_rate'].mean()
    top_c, top_v = by_c.idxmax(), by_c.max()
    low_c, low_v = by_c.idxmin(), by_c.min()
    cards = [
        ('k1', 'Countries in view', f"{filtered['country'].nunique()}", f"{filtered['Region'].nunique()} regions"),
        ('k2', 'Mean inflation', f"{filtered['inflation_rate'].mean():.2f}%", "selected period"),
        ('k3', 'Mean interest rate', f"{filtered['interest_rate'].mean():.2f}%", "policy rate"),
        ('k4', 'Highest inflation', f"{top_c}", f"{top_v:.2f}% average"),
        ('k5', 'Lowest inflation', f"{low_c}", f"{low_v:.2f}% average"),
    ]
    html = "<div class='kpi-row'>" + "".join(
        f"<div class='kpi {c}'><div class='lbl'>{l}</div><div class='val'>{v}</div><div class='sub'>{s}</div></div>"
        for c, l, v, s in cards
    ) + "</div>"
    return pn.pane.HTML(html)


# 1. Pie Chart
@pn.depends(region_select.param.value, economy_select.param.value)
def get_pie_chart(regions, economy):
    filtered = filter_latest(regions, economy)
    counts = filtered['Economy Classification'].value_counts().reset_index()
    fig = px.pie(
        counts, values='count', names='Economy Classification',
        title="1. Advanced vs. Emerging Economy Split (Pie Chart)",
        hole=0.4, color='Economy Classification', color_discrete_map=ECON_COLORS
    )
    fig.update_traces(marker=dict(line=dict(color=WHITE, width=2)), textinfo='percent+label')
    return polish(fig, 380)


# 2. Histogram
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_hist_chart(regions, economy, metric, date_range):
    countries = filter_dataframe(regions, economy, date_range)['country'].unique()
    raw_sub = raw_df[raw_df['country'].isin(countries)].copy()
    raw_sub['period'] = pd.to_datetime(raw_sub['date'], format='%Y-%m')
    raw_sub['Region'] = raw_sub['country'].map(REGION_MAP)
    start, end = date_range
    raw_sub = raw_sub[(raw_sub['period'] >= pd.Timestamp(start)) & (raw_sub['period'] <= pd.Timestamp(end))]
    fig = px.histogram(
        raw_sub, x=metric, nbins=30, color='Region', color_discrete_map=REGION_COLORS,
        pattern_shape='Region', pattern_shape_map=REGION_PATTERNS,
        title=f"2. Distribution of {metric} (Histogram, raw readings)",
    )
    fig.update_layout(barmode='stack')
    return polish(fig, 380)


# 3. Bar Chart
@pn.depends(region_select.param.value, economy_select.param.value, metric_select.param.value,
            date_range_slider.param.value)
def get_bar_chart(regions, economy, metric, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    avg_df = filtered.groupby('Region')[metric].mean().reset_index()
    fig = px.bar(
        avg_df, x='Region', y=metric, text_auto='.2f',
        title=f"3. Mean {metric} by Region (Bar Chart)",
        color='Region', color_discrete_map=REGION_COLORS
    )
    fig.update_traces(marker_line_width=0)
    return polish(fig, 380)


# 4. Barh Chart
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
    return polish(fig, 380)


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
        size='money_supply_m2', color='Region', color_discrete_map=REGION_COLORS,
        symbol='Region', symbol_map=REGION_SYMBOLS, hover_name='country',
        title="5. Interest Rate vs. Inflation Rate (Scatter Plot)",
    )
    fig.update_traces(marker=dict(line=dict(width=1, color=WHITE), opacity=0.85))
    return polish(fig, 380)


# 5b. Polynomial Regression Fit
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value,
            poly_degree_slider.param.value)
def get_poly_regression_plot(regions, economy, date_range, degree):
    filtered = filter_dataframe(regions, economy, date_range)
    agg = filtered.groupby(['country', 'Region'], as_index=False).agg(
        inflation_rate=('inflation_rate', 'mean'),
        interest_rate=('interest_rate', 'mean'),
        money_supply_m2=('money_supply_m2', 'mean'),
    ).dropna(subset=['interest_rate', 'inflation_rate'])

    fig = px.scatter(
        agg, x='interest_rate', y='inflation_rate',
        size='money_supply_m2', color='Region', color_discrete_map=REGION_COLORS,
        symbol='Region', symbol_map=REGION_SYMBOLS, hover_name='country',
        title=f"6. Interest Rate vs. Inflation Rate (Polynomial Fit - Degree {degree})",
    )
    fig.update_traces(marker=dict(line=dict(width=1, color=WHITE), opacity=0.85))

    if len(agg) >= degree + 1:
        X = agg[['interest_rate']].values
        y = agg['inflation_rate'].values

        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X, y)

        x_range = np.linspace(X.min() - 0.2, X.max() + 0.2, 100).reshape(-1, 1)
        y_pred = model.predict(x_range)
        r2 = r2_score(y, model.predict(X))

        fig.add_trace(
            go.Scatter(
                x=x_range.flatten(), y=y_pred,
                mode='lines', name=f'Poly Fit (Degree {degree}, R²={r2:.2f})',
                line=dict(color=CAR_RED, width=3, dash='dash')
            )
        )

    return polish(fig, 380)


# 6. Heatmap
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_heatmap(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    corr = filtered[NUMERIC_COLS].corr()
    fig = px.imshow(
        corr, text_auto=".2f",
        title="7. Macro Indicator Correlation Matrix (Heatmap)",
        color_continuous_scale=DIVERGING_SCALE, zmin=-1, zmax=1
    )
    return polish(fig, 420)


# 7. Map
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
        title=f"8. Global Distribution of Mean {metric} (Map, EU aggregate excluded)"
    )
    fig.update_geos(
        showframe=False, showcoastlines=True, coastlinecolor=GREY_LINE,
        projection_type='natural earth',
        showland=True, landcolor=GREY_BG, showocean=True, oceancolor=WHITE,
        showcountries=True, countrycolor=WHITE
    )
    return polish(fig, 420)


# 8. Line Chart (one colored line per region)
@pn.depends(region_select.param.value, metric_select.param.value, date_range_slider.param.value)
def get_line_chart(regions, metric, date_range):
    ts_filtered = filter_dataframe(regions, 'All', date_range)
    avg_ts = ts_filtered.groupby(['period', 'Region'])[metric].mean().reset_index()
    fig = px.line(
        avg_ts, x='period', y=metric, color='Region', color_discrete_map=REGION_COLORS,
        line_dash='Region', line_dash_map=REGION_DASH, symbol='Region', symbol_map=REGION_SYMBOLS,
        title=f"9. Historical Trend of {metric} by Region (Line Chart)",
        markers=True
    )
    fig.update_traces(line=dict(width=2.5))
    return polish(fig, 380)


# 9. Boxplot
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_boxplot(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    fig = px.box(
        filtered, x='Economy Classification', y='inflation_rate',
        color='Economy Classification', color_discrete_map=ECON_COLORS, points="all",
        title="10. Inflation Rate Dispersion by Economy Classification (Boxplot)"
    )
    return polish(fig, 380)


# Data Table
@pn.depends(region_select.param.value, economy_select.param.value, date_range_slider.param.value)
def get_table(regions, economy, date_range):
    filtered = filter_dataframe(regions, economy, date_range)
    stats = filtered[NUMERIC_COLS].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]
    stats = stats.reset_index().rename(columns={'index': 'Indicator', '50%': 'median'})
    return pn.widgets.Tabulator(
        stats, pagination='remote', page_size=10, height=330,
        theme='bootstrap5', show_index=False,
        formatters={c: {'type': 'progress', 'max': float(stats[c].max()) or 1,
                        'color': [CAR_GREEN]}
                    for c in ['mean']},
    )


# ---------------------------------------------------------
# 4. DEEP LEARNING WORKFLOW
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
        color_discrete_sequence=[CAR_RED]
    )
    fig_loss.update_traces(line=dict(width=3), fill='tozeroy', fillcolor="rgba(210,16,52,0.15)")
    polish(fig_loss, 380)

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train.ravel())
    rf_preds = rf.predict(X_test)
    rf_r2 = r2_score(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))

    # Model comparison chart
    cmp_df = pd.DataFrame({
        'Model': ['PyTorch NN', 'Random Forest', 'PyTorch NN', 'Random Forest'],
        'Metric': ['R²', 'R²', 'RMSE', 'RMSE'],
        'Value': [r2, rf_r2, rmse, rf_rmse],
    })
    fig_cmp = px.bar(
        cmp_df, x='Metric', y='Value', color='Model', barmode='group', text_auto='.3f',
        color_discrete_map={'PyTorch NN': CAR_BLUE, 'Random Forest': CAR_GREEN},
        title="Model Comparison: Deep Learning vs. Random Forest"
    )
    polish(fig_cmp, 380)

    dl_card = pn.Column(
        pn.pane.HTML(f"<div class='sec-head sec-blue'>🧠 PyTorch Deep Learning Results · Target: "
                     f"<b>{target_col}</b></div>"),
        pn.Row(
            pn.indicators.Number(name='Deep Learning R² Score', value=r2, format='{value:.3f}',
                                 colors=[(0.5, CAR_RED), (1, CAR_GREEN)],
                                 css_classes=['car-card', 'c1']),
            pn.indicators.Number(name='Deep Learning RMSE', value=rmse, format='{value:.3f}',
                                 colors=[(1, CAR_BLUE)], css_classes=['car-card', 'c2']),
            pn.indicators.Number(name='Random Forest R²', value=rf_r2, format='{value:.3f}',
                                 colors=[(1, CAR_GREEN)], css_classes=['car-card', 'c3']),
            pn.indicators.Number(name='Random Forest RMSE', value=rf_rmse, format='{value:.3f}',
                                 colors=[(1, CAR_BLUE)], css_classes=['car-card', 'c4']),
        ),
        pn.Row(
            pn.Column(pn.pane.Plotly(fig_loss), css_classes=['car-card', 'c4']),
            pn.Column(pn.pane.Plotly(fig_cmp), css_classes=['car-card', 'c2']),
        ),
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
        f"**Target Entity:** {country_name}\n\n"
        f"**Context Vectors / Keywords:** `{top_keywords}`\n\n"
        f"**Analysis:**\n\n"
        f"{country_name} is located in the **{country_row['Region']}** region with an "
        f"**{country_row['Economy Classification']}** economy classification. Latest reading shows "
        f"inflation at **{country_row['inflation_rate']:.2f}%** against a policy interest rate of "
        f"**{country_row['interest_rate']:.2f}%**, with unemployment at **{country_row['unemployment_rate']:.2f}%**."
    )

    return pn.Column(
        pn.pane.HTML("<div class='sec-head sec-green'>🔍 1. Retrieved Document Context (Vector DB / RAG)</div>"),
        pn.pane.Markdown(retrieved_context, styles={'background': WHITE, 'border-left': f'6px solid {CAR_GREEN}', 'padding': '10px 14px', 'color': TEXT}),
        pn.pane.HTML("<div class='sec-head sec-red'>🤖 2. Generated Response (LLM Engine)</div>"),
        pn.pane.Markdown(simulated_llm_response, styles={'background': WHITE, 'border-left': f'6px solid {CAR_RED}', 'padding': '10px 14px', 'color': TEXT}),
    )


# ---------------------------------------------------------
# 6. PDF GENERATION ENGINE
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
        textColor=colors.HexColor(TEXT), spaceAfter=15
    )
    body_style = ParagraphStyle(
        'BodyText', parent=styles['Normal'], fontSize=9, leading=13,
        textColor=colors.HexColor(TEXT)
    )

    regions, economy, date_range = region_select.value, economy_select.value, date_range_slider.value
    metric, top_n = metric_select.value, top_n_slider.value
    degree = poly_degree_slider.value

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
        (get_poly_regression_plot(regions, economy, date_range, degree),
         f"<b>5b. Polynomial Regression Fit</b><br/><br/>Polynomial trend fit (Degree = {degree}) modeling non-linear interest vs. inflation dynamics."),
        (get_heatmap(regions, economy, date_range),
         "<b>6. Heatmap: Indicator Correlations</b><br/><br/>Pairwise correlation coefficients between macroeconomic indicators."),
        (get_geo_map(regions, economy, metric, date_range),
         f"<b>7. Geospatial Map: Global {metric}</b><br/><br/>Choropleth of mean {metric} by country (EU aggregate excluded)."),
        (get_line_chart(regions, metric, date_range),
         f"<b>8. Line Chart: Historical Trend of {metric}</b><br/><br/>Monthly trend of {metric} by region."),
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
        ('LINEBELOW', (0, 0), (-1, -1), 0.5, colors.HexColor(GREY_LINE)),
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
def card(obj, color_class='c1'):
    """Wrap a chart in a colored-top white card."""
    return pn.Column(pn.pane.Plotly(obj, sizing_mode="stretch_width"), css_classes=['car-card', color_class])


sidebar = pn.Column(
    pn.pane.HTML("<div class='sidebar-title'>⚙️ Filters</div>"),
    region_select,
    economy_select,
    metric_select,
    date_range_slider,
    top_n_slider,
    pn.pane.HTML("<div class='sidebar-title yellow'>📈 Polynomial Regression (Plot 5b)</div>"),
    poly_degree_slider,
    pn.pane.HTML("<div class='sidebar-title red'>🧠 Deep Learning Parameters</div>"),
    target_var_select,
    epochs_slider,
    lr_select,
    pn.pane.HTML("<div class='sidebar-title green'>📄 Export Options</div>"),
    pdf_download_button,
    width=300
)

banner = pn.pane.HTML(
    "<div class='car-banner'><h2>Global Post-COVID Inflation Monitor</h2>"
    "<p>Interactive macroeconomic analytics across 20 economies · use the filters on the left to explore "
    "regions, economy type and time period.</p>"
    "<div class='flag-strip'><div class='red'></div></div></div>"
)

tabs = pn.Tabs(
    ("📊 Visual Analytics", pn.Column(
        banner,
        get_kpi_cards,
        pn.pane.HTML("<div class='sec-head sec-blue'>Composition & Distribution</div>"),
        pn.Row(card(get_pie_chart, 'c1'), card(get_hist_chart, 'c2')),
        pn.pane.HTML("<div class='sec-head sec-green'>Regional & Country Comparison</div>"),
        pn.Row(card(get_bar_chart, 'c3'), card(get_barh_chart, 'c4')),
        pn.pane.HTML("<div class='sec-head sec-yellow'>Relationships & Correlations</div>"),
        pn.Row(card(get_scatter_plot, 'c5'), card(get_poly_regression_plot, 'c6')),
        pn.Row(card(get_heatmap, 'c1'), card(get_geo_map, 'c2')),
        pn.pane.HTML("<div class='sec-head sec-red'>Trends & Dispersion</div>"),
        pn.Row(card(get_line_chart, 'c3'), card(get_boxplot, 'c4')),
        pn.pane.HTML("<div class='sec-head sec-blue'>📋 Descriptive Statistics</div>"),
        pn.Column(get_table, css_classes=['car-card', 'c1']),
    )),
    ("🧠 PyTorch Deep Learning Model", pn.Column(banner, run_dl_pipeline)),
    ("💬 NLP & Modern LLM RAG Workflow", pn.Column(
        banner,
        pn.pane.HTML("<div class='sec-head sec-green'>Modern RAG & Text Analytics Pipeline</div>"),
        pn.Column(nlp_country_select, prompt_input, nlp_run_btn, css_classes=['car-card', 'c4']),
        run_nlp_llm_workflow
    ))
)

template = pn.template.FastListTemplate(
    title="Global Post-COVID Inflation · Data Science, Deep Learning & LLM Portal",
    sidebar=[sidebar],
    main=[tabs],
    accent_base_color=CAR_BLUE,
    header_background=CAR_BLUE,
    header_color=WHITE,
    sidebar_width=320,
    main_layout=None,
)

template.servable()