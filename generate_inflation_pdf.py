"""
Global Post-COVID Inflation Report -> PDF
Layout: 2 charts per page, each chart has its explanatory text on the LEFT.

Usage:
    python generate_inflation_pdf.py [path/to/global_inflation_post_covid.csv] [output.pdf]

Requires: pandas numpy plotly==5.24.1 kaleido==0.2.1 scikit-learn reportlab
"""
import io
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "global_inflation_post_covid.csv"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "Global_Inflation_Report.pdf"

# ------------------------------------------------------------------ palette
WB_NAVY, WB_BLUE, WB_TEAL, WB_GREEN = "#002244", "#009FDA", "#00A9A5", "#3BB273"
WB_GOLD, WB_ORANGE, WB_RED, WB_PURPLE, WB_PINK = "#F5A623", "#F26B38", "#D7263D", "#7B4B94", "#E0479E"
PALETTE = [WB_BLUE, WB_ORANGE, WB_GREEN, WB_PURPLE, WB_GOLD, WB_PINK, WB_TEAL, WB_RED]
REGION_COLORS = {'North America': WB_BLUE, 'South America': WB_GREEN, 'Europe': WB_PURPLE,
                 'Asia': WB_ORANGE, 'Middle East': WB_GOLD, 'Africa': WB_RED, 'Oceania': WB_TEAL}
ECON_COLORS = {'Advanced': WB_BLUE, 'Emerging': WB_ORANGE}
DIVERGING_SCALE = [WB_RED, WB_ORANGE, "#FFF6D5", WB_TEAL, WB_BLUE]
SEQUENTIAL_SCALE = ["#E6F6FC", WB_BLUE, WB_TEAL, WB_GOLD, WB_ORANGE, WB_RED]

pio.templates["plotly_white"].layout.colorway = PALETTE
pio.templates.default = "plotly_white"

# ------------------------------------------------------------------ data
NUMERIC_COLS = ['inflation_rate', 'interest_rate', 'oil_price', 'gdp_growth', 'unemployment_rate',
                'money_supply_m2', 'exchange_rate_usd', 'food_price_index', 'supply_chain_index']
REGION_MAP = {
    'USA': 'North America', 'CAN': 'North America', 'MEX': 'North America',
    'BRA': 'South America', 'ARG': 'South America',
    'EU': 'Europe', 'GBR': 'Europe', 'RUS': 'Europe', 'TUR': 'Europe',
    'CHN': 'Asia', 'JPN': 'Asia', 'KOR': 'Asia', 'IND': 'Asia',
    'VNM': 'Asia', 'IDN': 'Asia', 'THA': 'Asia', 'PHL': 'Asia',
    'SAU': 'Middle East', 'ZAF': 'Africa', 'AUS': 'Oceania',
}
ECONOMY_CLASS_MAP = {
    'USA': 'Advanced', 'EU': 'Advanced', 'GBR': 'Advanced', 'JPN': 'Advanced',
    'CAN': 'Advanced', 'AUS': 'Advanced', 'KOR': 'Advanced',
    'CHN': 'Emerging', 'IND': 'Emerging', 'BRA': 'Emerging', 'RUS': 'Emerging',
    'MEX': 'Emerging', 'IDN': 'Emerging', 'TUR': 'Emerging', 'SAU': 'Emerging',
    'ARG': 'Emerging', 'THA': 'Emerging', 'PHL': 'Emerging', 'VNM': 'Emerging', 'ZAF': 'Emerging',
}
MAP_ELIGIBLE = [c for c in REGION_MAP if c != 'EU']

raw = pd.read_csv(CSV_PATH)
raw['country'] = raw['country'].astype(str)
agg = {c: 'mean' if c == 'inflation_rate' else 'first' for c in NUMERIC_COLS}
df = raw.groupby(['country', 'date'], as_index=False).agg(agg)
df['period'] = pd.to_datetime(df['date'], format='%Y-%m')
df['Region'] = df['country'].map(REGION_MAP)
df['Economy Classification'] = df['country'].map(ECONOMY_CLASS_MAP)
df_latest = df.sort_values('period').groupby('country').tail(1).reset_index(drop=True)

# ------------------------------------------------------------------ report settings
METRIC = 'inflation_rate'
TOP_N = 10
POLY_DEGREE = 2
PERIOD = (df['period'].min(), df['period'].max())


def polish(fig, height=560):
    fig.update_layout(
        paper_bgcolor="white", plot_bgcolor="white", height=height,
        margin=dict(l=45, r=20, t=50, b=40),
        font=dict(family="Helvetica, Arial, sans-serif", size=11, color="#26364a"),
        title=dict(font=dict(size=13, color=WB_NAVY), x=0.02),
        legend=dict(bgcolor="rgba(255,255,255,0.6)", font=dict(size=9)),
    )
    fig.update_xaxes(gridcolor="#E3EBF3", zerolinecolor="#E3EBF3")
    fig.update_yaxes(gridcolor="#E3EBF3", zerolinecolor="#E3EBF3")
    return fig


def per_country():
    return df.groupby(['country', 'Region'], as_index=False).agg(
        inflation_rate=('inflation_rate', 'mean'), interest_rate=('interest_rate', 'mean'),
        money_supply_m2=('money_supply_m2', 'mean')).dropna(subset=['interest_rate', 'inflation_rate'])


# ------------------------------------------------------------------ charts + data-driven text
# Each builder returns (figure, heading, [paragraphs]) so the text reflects the real numbers.
def pie():
    counts = df_latest['Economy Classification'].value_counts().reset_index()
    counts.columns = ['Economy Classification', 'count']
    fig = px.pie(counts, values='count', names='Economy Classification', hole=0.4,
                 color='Economy Classification', color_discrete_map=ECON_COLORS,
                 title="Advanced vs. Emerging Economies")
    fig.update_traces(marker=dict(line=dict(color="#fff", width=2)), textinfo='percent+label')
    c = dict(zip(counts.iloc[:, 0], counts.iloc[:, 1]))
    return (polish(fig), "1. Pie Chart: Economy Split", [
        "Share of countries in each economy classification.",
        f"The panel covers <b>{sum(c.values())}</b> economies: <b>{c.get('Advanced', 0)}</b> advanced and "
        f"<b>{c.get('Emerging', 0)}</b> emerging."])


def hist():
    fig = px.histogram(raw.assign(Region=raw['country'].map(REGION_MAP)), x=METRIC, nbins=30,
                       color='Region', color_discrete_map=REGION_COLORS,
                       title="Distribution of inflation_rate")
    fig.update_layout(barmode='stack')
    s = raw[METRIC].dropna()
    return (polish(fig), "2. Histogram: Inflation Distribution", [
        "Frequency distribution of all raw monthly inflation readings, stacked by region.",
        f"Median: <b>{s.median():.2f}%</b>. Mean: <b>{s.mean():.2f}%</b>. "
        f"Range: <b>{s.min():.2f}%</b> to <b>{s.max():.2f}%</b>."])


def bar():
    a = df.groupby('Region')[METRIC].mean().reset_index()
    fig = px.bar(a, x='Region', y=METRIC, text_auto='.2f', color='Region',
                 color_discrete_map=REGION_COLORS, title="Mean inflation_rate by Region")
    fig.update_layout(showlegend=False)
    hi, lo = a.loc[a[METRIC].idxmax()], a.loc[a[METRIC].idxmin()]
    return (polish(fig), "3. Bar Chart: Mean Inflation by Region", [
        "Average inflation rate per region over the full period.",
        f"Highest: <b>{hi['Region']}</b> ({hi[METRIC]:.2f}%). Lowest: <b>{lo['Region']}</b> ({lo[METRIC]:.2f}%)."])


def barh():
    r = df.groupby('country', as_index=False)[METRIC].mean().sort_values(METRIC, ascending=False).head(TOP_N)
    fig = px.bar(r, x=METRIC, y='country', orientation='h', color=METRIC,
                 color_continuous_scale=SEQUENTIAL_SCALE, title=f"Top {TOP_N} Countries by Mean inflation_rate")
    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, coloraxis_showscale=False)
    top = r.iloc[0]
    return (polish(fig), f"4. Horizontal Bar: Top {TOP_N} Ranking", [
        f"Countries ranked by mean inflation over the period (top {TOP_N}).",
        f"<b>{top['country']}</b> leads at <b>{top[METRIC]:.2f}%</b>."])


def scatter():
    a = per_country()
    fig = px.scatter(a, x='interest_rate', y='inflation_rate', size='money_supply_m2', color='Region',
                     color_discrete_map=REGION_COLORS, hover_name='country',
                     title="Interest Rate vs. Inflation Rate")
    fig.update_traces(marker=dict(line=dict(width=1, color="#fff"), opacity=0.85))
    corr = a['interest_rate'].corr(a['inflation_rate'])
    return (polish(fig), "5. Scatter Plot: Interest vs. Inflation", [
        "Each bubble is a country; bubble size reflects money supply (M2).",
        f"Correlation between interest and inflation: <b>{corr:.2f}</b>."])


def poly():
    a = per_country()
    fig = px.scatter(a, x='interest_rate', y='inflation_rate', size='money_supply_m2', color='Region',
                     color_discrete_map=REGION_COLORS, hover_name='country',
                     title=f"Polynomial Fit (Degree {POLY_DEGREE})")
    fig.update_traces(marker=dict(line=dict(width=1, color="#fff"), opacity=0.85))
    X, y = a[['interest_rate']].values, a['inflation_rate'].values
    m = make_pipeline(PolynomialFeatures(POLY_DEGREE), LinearRegression()).fit(X, y)
    xr = np.linspace(X.min() - 0.2, X.max() + 0.2, 100).reshape(-1, 1)
    r2 = r2_score(y, m.predict(X))
    fig.add_trace(go.Scatter(x=xr.ravel(), y=m.predict(xr), mode='lines',
                             name=f'Fit (R²={r2:.2f})', line=dict(color=WB_NAVY, width=3, dash='dash')))
    return (polish(fig), "6. Polynomial Regression Fit", [
        f"Degree-{POLY_DEGREE} polynomial trend modelling the non-linear link between interest rates and inflation.",
        f"Goodness of fit: R² = <b>{r2:.2f}</b>."])


def heatmap():
    corr = df[NUMERIC_COLS].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=DIVERGING_SCALE, zmin=-1, zmax=1,
                    title="Macro Indicator Correlation Matrix")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=8))
    fig.update_yaxes(tickfont=dict(size=8))
    p = corr['inflation_rate'].drop('inflation_rate')
    return (polish(fig, 600), "7. Heatmap: Indicator Correlations", [
        "Pairwise correlation coefficients between macroeconomic indicators.",
        f"Most related to inflation: <b>{p.abs().idxmax()}</b> ({p[p.abs().idxmax()]:+.2f})."])


def geo():
    a = df[df['country'].isin(MAP_ELIGIBLE)].groupby('country', as_index=False)[METRIC].mean()
    fig = px.choropleth(a, locations="country", color=METRIC, hover_name="country",
                        color_continuous_scale=SEQUENTIAL_SCALE, title="Global Mean inflation_rate")
    fig.update_geos(showframe=False, showcoastlines=True, coastlinecolor="#9FB6CC",
                    projection_type='natural earth', showland=True, landcolor="#E9EEF3",
                    showocean=True, oceancolor="#D6ECF8", showcountries=True, countrycolor="#fff")
    fig.update_layout(coloraxis_colorbar=dict(thickness=10, len=0.7))
    return (polish(fig, 600), "8. Geospatial Map", [
        "Choropleth of mean inflation by country (the EU aggregate is excluded because it has no single ISO code).",
        f"Mapped countries: <b>{len(a)}</b>."])


def line():
    a = df.groupby(['period', 'Region'])[METRIC].mean().reset_index()
    fig = px.line(a, x='period', y=METRIC, color='Region', color_discrete_map=REGION_COLORS,
                  title="Historical Trend of inflation_rate by Region")
    fig.update_traces(line=dict(width=2))
    g = df.groupby('period')[METRIC].mean()
    return (polish(fig), "9. Line Chart: Historical Trend", [
        "Monthly average inflation, one line per region.",
        f"Global average peaked at <b>{g.max():.2f}%</b> in <b>{g.idxmax():%Y-%m}</b> and was "
        f"<b>{g.iloc[-1]:.2f}%</b> in the latest month."])


def box():
    fig = px.box(df, x='Economy Classification', y='inflation_rate', color='Economy Classification',
                 color_discrete_map=ECON_COLORS, points="all", title="Inflation Dispersion by Economy Type")
    fig.update_layout(showlegend=False)
    med = df.groupby('Economy Classification')[METRIC].median()
    return (polish(fig), "10. Boxplot: Inflation Dispersion", [
        "Median, quartiles and spread of inflation by economy classification.",
        "Median inflation: " + ", ".join(f"<b>{k}</b> {v:.2f}%" for k, v in med.items()) + "."])


def geo_fallback():
    """Used only if the map can't be rendered (plotly needs to download world outlines from cdn.plot.ly)."""
    a = df[df['country'].isin(MAP_ELIGIBLE)].groupby('country', as_index=False)[METRIC].mean()
    a = a.sort_values(METRIC)
    fig = px.bar(a, x=METRIC, y='country', orientation='h', color=METRIC,
                 color_continuous_scale=SEQUENTIAL_SCALE, title="Mean inflation_rate by Country (map unavailable offline)")
    fig.update_layout(coloraxis_showscale=False)
    return (polish(fig, 600), "8. Geospatial Map (offline fallback)", [
        "The world map could not be drawn because plotly could not download its map outlines (no internet). "
        "Country values are shown as a bar chart instead; re-run with internet access to get the choropleth.",
        f"Countries: <b>{len(a)}</b>."])


CHARTS = [pie, hist, bar, barh, scatter, poly, heatmap, geo, line, box]

# ------------------------------------------------------------------ PDF layout
styles = getSampleStyleSheet()
H_STYLE = ParagraphStyle('H', parent=styles['Heading2'], fontSize=12, leading=15,
                         textColor=colors.HexColor(WB_NAVY), spaceAfter=6)
B_STYLE = ParagraphStyle('B', parent=styles['Normal'], fontSize=9.5, leading=14,
                         textColor=colors.HexColor("#2c2c2c"), spaceAfter=6)
TITLE = ParagraphStyle('T', parent=styles['Title'], fontSize=18, leading=22,
                       textColor=colors.HexColor(WB_NAVY), alignment=0, spaceAfter=2)
SUB = ParagraphStyle('S', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor("#5a6b7d"))

PAGE_W, PAGE_H = letter
MARGIN = 0.6 * inch
TEXT_W, IMG_W, IMG_H = 2.3 * inch, 4.7 * inch, 3.0 * inch
ACCENTS = [WB_BLUE, WB_ORANGE, WB_GREEN, WB_PURPLE, WB_GOLD]


def row(fig, heading, paras, accent):
    png = pio.to_image(fig, format='png', width=780, height=fig.layout.height * 780 / 780, scale=2)
    h = IMG_W * fig.layout.height / 780
    img = RLImage(io.BytesIO(png), width=IMG_W, height=h)
    text = [Paragraph(heading, H_STYLE)] + [Paragraph(p, B_STYLE) for p in paras]
    t = Table([[text, img]], colWidths=[TEXT_W + 0.15 * inch, IMG_W])
    t.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LINEBEFORE', (0, 0), (0, 0), 3, colors.HexColor(accent)),
        ('LEFTPADDING', (0, 0), (0, 0), 10), ('RIGHTPADDING', (0, 0), (0, 0), 12),
        ('LEFTPADDING', (1, 0), (1, 0), 0), ('RIGHTPADDING', (1, 0), (1, 0), 0),
    ]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.HexColor("#8a97a6"))
    canvas.drawString(MARGIN, 0.4 * inch, "Global Post-COVID Inflation Report")
    canvas.drawRightString(PAGE_W - MARGIN, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(OUT_PATH, pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                        topMargin=0.6 * inch, bottomMargin=0.65 * inch,
                        title="Global Post-COVID Inflation Report")
story = []
_TITLE_BLOCK = [Paragraph("Global Post-COVID Inflation Report", TITLE),
                Paragraph(f"{df['country'].nunique()} economies · {PERIOD[0]:%Y-%m} to {PERIOD[1]:%Y-%m}", SUB),
                Spacer(1, 18)]
_CHART_PAGES_START = len(story)
for i in range(0, len(CHARTS), 2):          # exactly 2 charts per page
    for j, builder in enumerate(CHARTS[i:i + 2]):
        accent = ACCENTS[(i // 2 + j) % len(ACCENTS)]
        try:
            story.append(row(*builder(), accent))
        except ValueError as e:
            if builder is not geo:
                raise
            print("WARNING: map render failed, using fallback chart:", str(e)[:120])
            story.append(row(*geo_fallback(), accent))
        story.append(Spacer(1, 40))
    if i + 2 < len(CHARTS):
        story.append(PageBreak())

# ---- Page 6: headline KPIs + descriptive statistics table
def summary_page():
    by_c = df.groupby('country')['inflation_rate'].mean()
    kpis = [
        (WB_BLUE, "Countries", f"{df['country'].nunique()}", f"{df['Region'].nunique()} regions"),
        (WB_ORANGE, "Mean inflation", f"{df['inflation_rate'].mean():.2f}%", "full period"),
        (WB_GREEN, "Mean interest rate", f"{df['interest_rate'].mean():.2f}%", "policy rate"),
        (WB_PURPLE, "Highest inflation", by_c.idxmax(), f"{by_c.max():.2f}% avg"),
        (WB_GOLD, "Lowest inflation", by_c.idxmin(), f"{by_c.min():.2f}% avg"),
    ]
    white = ParagraphStyle('w', parent=styles['Normal'], textColor=colors.white, fontSize=8, leading=11, alignment=1)
    big = ParagraphStyle('wb', parent=white, fontSize=13, leading=17, fontName='Helvetica-Bold')
    cells = [[Paragraph(l, white), ] for _, l, _, _ in kpis]
    kpi_tbl = Table([[[Paragraph(l, white), Paragraph(v, big), Paragraph(sub, white)] for _, l, v, sub in kpis]],
                    colWidths=[1.42 * inch] * 5)
    kpi_tbl.setStyle(TableStyle(
        [('BACKGROUND', (i, 0), (i, 0), colors.HexColor(c)) for i, (c, *_ ) in enumerate(kpis)] +
        [('LINEAFTER', (0, 0), (-2, 0), 4, colors.white), ('TOPPADDING', (0, 0), (-1, -1), 8),
         ('BOTTOMPADDING', (0, 0), (-1, -1), 8), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))

    st = df[NUMERIC_COLS].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]
    rows = [["Indicator", "Count", "Mean", "Std", "Min", "Median", "Max"]]
    for name, r in st.iterrows():
        rows.append([name, f"{int(r['count'])}"] + [f"{r[c]:,.2f}" for c in ['mean', 'std', 'min', '50%', 'max']])
    tbl = Table(rows, colWidths=[1.7 * inch] + [0.9 * inch] * 6, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(WB_NAVY)), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (1, 0), (-1, -1), 'RIGHT'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF4F9")]),
        ('LINEBELOW', (0, 0), (-1, -1), 0.4, colors.HexColor("#d9d9d9")),
        ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    return [Paragraph("Key Figures &amp; Descriptive Statistics", H_STYLE),
            Paragraph("Headline numbers and summary statistics for every macroeconomic indicator "
                      "across all countries and months in the dataset.", B_STYLE),
            Spacer(1, 10), kpi_tbl, Spacer(1, 24), tbl]



# Summary page goes FIRST, then the 5 chart pages
story = _TITLE_BLOCK + summary_page() + [PageBreak()] + story

doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Saved {OUT_PATH}")
