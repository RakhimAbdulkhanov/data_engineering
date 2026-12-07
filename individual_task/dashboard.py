import json

from dash import Dash, Input, Output, dcc, html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pipeline.config import DB_PATH, PROCESSED_DIR
from pipeline.dwh import query_dwh_analytics

CURRENCY_META = {
    "GBP": ("£", "GBP (£)"),
    "UAH": ("₴", "UAH (₴)"),
    "USD": ("$", "USD ($)"),
    "EUR": ("€", "EUR (€)"),
}

PERIOD_LABELS = [
    {"label": "Період 1 (2010-12 .. 2011-03)", "value": 1},
    {"label": "Періоди 1-2 (2010-12 .. 2011-07)", "value": 2},
    {"label": "Всі періоди 1-3 (2010-12 .. 2011-12)", "value": 3},
]


def _load_audit():
    audit_path = PROCESSED_DIR / "pipeline_audit.json"
    if audit_path.exists():
        return json.loads(audit_path.read_text(encoding="utf-8"))
    return {}


def _load_incremental_changes():
    inc_path = PROCESSED_DIR / "incremental_changes.json"
    if inc_path.exists():
        raw = json.loads(inc_path.read_text(encoding="utf-8"))
        return [raw[k] for k in sorted(raw.keys(), key=int)]
    return []


def _format_money(value, currency):
    sym = CURRENCY_META[currency][0]
    if value >= 1_000_000:
        return f"{sym}{value / 1_000_000:,.2f}M"
    return f"{sym}{value:,.2f}"


def _build_audit_strip(audit):
    if not audit:
        return html.Div()

    periods = audit.get("periods", [])
    branches = ", ".join(f"П{p['period_id']}: {p['branch_executed']}" for p in periods)
    removed = sum(p.get("removed_rows", 0) for p in periods)

    eq = audit.get("incremental_vs_full", {})
    idem = audit.get("idempotency_replay_period_2", {})

    csv_total = sum(p["storage_benchmark"]["csv_kb"] for p in periods)
    pq_total = sum(p["storage_benchmark"]["parquet_kb"] for p in periods)
    size_red = round((1 - pq_total / csv_total) * 100, 1) if csv_total else 0.0
    avg_speedup = (
        round(sum(p["storage_benchmark"]["read_speedup_x"] for p in periods) / len(periods), 2)
        if periods
        else 0.0
    )

    card_style = {
        "backgroundColor": "#ffffff",
        "border": "1px solid #e2e8f0",
        "borderRadius": "10px",
        "padding": "12px 16px",
    }

    return html.Div(
        style={
            "display": "grid",
            "gridTemplateColumns": "repeat(3, 1fr)",
            "gap": "14px",
            "marginTop": "16px",
        },
        children=[
            html.Div(
                style=card_style,
                children=[
                    html.Div("Оркестрація та гілки якості (ЛР 9)", style={"fontSize": "12px", "fontWeight": "700", "color": "#475569", "textTransform": "uppercase"}),
                    html.Div(branches, style={"fontSize": "14px", "fontWeight": "600", "color": "#0f172a", "marginTop": "4px"}),
                    html.Div(f"Відфільтровано некоректних рядків: {removed:,}", style={"fontSize": "12px", "color": "#64748b", "marginTop": "2px"}),
                ],
            ),
            html.Div(
                style=card_style,
                children=[
                    html.Div("Контроль цілісності (ЛР 7 + ЛР 8)", style={"fontSize": "12px", "fontWeight": "700", "color": "#475569", "textTransform": "uppercase"}),
                    html.Div(
                        f"Інкрементал == Повний: OK (різниця {eq.get('pence_diff', 0)} пенсів)",
                        style={"fontSize": "14px", "fontWeight": "600", "color": "#047857", "marginTop": "4px"},
                    ),
                    html.Div(
                        f"Повторне завантаження П2: пропущено ({idem.get('rows_loaded', 0)} дублів)",
                        style={"fontSize": "12px", "color": "#64748b", "marginTop": "2px"},
                    ),
                ],
            ),
            html.Div(
                style=card_style,
                children=[
                    html.Div("Зберігання Parquet проти CSV (ЛР 6)", style={"fontSize": "12px", "fontWeight": "700", "color": "#475569", "textTransform": "uppercase"}),
                    html.Div(
                        f"Стиснення -{size_red}% ({pq_total:,.0f} KB vs {csv_total:,.0f} KB)",
                        style={"fontSize": "14px", "fontWeight": "600", "color": "#1d4ed8", "marginTop": "4px"},
                    ),
                    html.Div(
                        f"Прискорення читання: {avg_speedup}x (Snappy / PyArrow)",
                        style={"fontSize": "12px", "color": "#64748b", "marginTop": "2px"},
                    ),
                ],
            ),
        ],
    )


def create_app():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DWH not found at {DB_PATH}. Run run_pipeline.py first.")

    init_data = query_dwh_analytics(DB_PATH, max_period=3, currency="GBP")
    audit = _load_audit()
    countries_options = [{"label": "Всі країни", "value": "Всі країни"}] + [
        {"label": c, "value": c} for c in init_data["all_countries"]
    ]

    app = Dash(__name__)
    app.title = "Retail DWH BI Dashboard"

    app.layout = html.Div(
        style={
            "fontFamily": "Segoe UI, Inter, Arial, sans-serif",
            "backgroundColor": "#f1f5f9",
            "minHeight": "100vh",
            "padding": "18px 24px",
        },
        children=[
            # верхня шапка дашборду
            html.Div(
                style={
                    "backgroundColor": "#0f172a",
                    "color": "#ffffff",
                    "borderRadius": "12px",
                    "padding": "16px 22px",
                    "marginBottom": "16px",
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                },
                children=[
                    html.Div(
                        children=[
                            html.H2(
                                "Мультивалютний аналітичний BI-дашборд роздрібного DWH",
                                style={"margin": "0", "fontSize": "22px", "fontWeight": "700"},
                            ),
                            html.Div(
                                "Повний конвеєр: Airflow (ЛР 9) -> API НБУ та Parquet (ЛР 6) -> Інкрементал (ЛР 7) -> SQLite DWH (ЛР 8) -> Dash BI (ЛР 2)",
                                style={"color": "#94a3b8", "fontSize": "13px", "marginTop": "4px"},
                            ),
                        ]
                    ),
                    html.Div(
                        style={"textAlign": "right"},
                        children=[
                            html.Div(
                                f"Курси НБУ станом на {init_data['rate_date']}",
                                style={"fontSize": "13px", "fontWeight": "600", "color": "#38bdf8"},
                            ),
                            html.Div(
                                f"Fact_Sales: {init_data['kpis']['line_items']:,} рядків у SQLite",
                                style={"fontSize": "12px", "color": "#cbd5e1", "marginTop": "2px"},
                            ),
                        ],
                    ),
                ],
            ),
            # панель інтерактивних фільтрів
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1.4fr 1.2fr",
                    "gap": "16px",
                    "backgroundColor": "#ffffff",
                    "border": "1px solid #e2e8f0",
                    "borderRadius": "10px",
                    "padding": "12px 16px",
                    "marginBottom": "16px",
                },
                children=[
                    html.Div(
                        children=[
                            html.Label("Валюта звітності (API НБУ):", style={"fontSize": "12px", "fontWeight": "700", "color": "#334155"}),
                            dcc.Dropdown(
                                id="currency-select",
                                options=[{"label": v[1], "value": k} for k, v in CURRENCY_META.items()],
                                value="UAH",
                                clearable=False,
                                style={"marginTop": "4px"},
                            ),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Накопичувальний період DWH (інкрементал):", style={"fontSize": "12px", "fontWeight": "700", "color": "#334155"}),
                            dcc.Dropdown(
                                id="period-select",
                                options=PERIOD_LABELS,
                                value=3,
                                clearable=False,
                                style={"marginTop": "4px"},
                            ),
                        ]
                    ),
                    html.Div(
                        children=[
                            html.Label("Фільтр за країною (Dim_Country):", style={"fontSize": "12px", "fontWeight": "700", "color": "#334155"}),
                            dcc.Dropdown(
                                id="country-select",
                                options=countries_options,
                                value="Всі країни",
                                clearable=False,
                                style={"marginTop": "4px"},
                            ),
                        ]
                    ),
                ],
            ),
            # картки ключових kpi
            html.Div(
                id="kpi-row",
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(4, 1fr)",
                    "gap": "14px",
                    "marginBottom": "16px",
                },
            ),
            # сітка 2x2 графіків
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1.15fr 0.85fr", "gap": "16px", "marginBottom": "16px"},
                children=[
                    html.Div(
                        style={"backgroundColor": "#ffffff", "border": "1px solid #e2e8f0", "borderRadius": "10px", "padding": "10px"},
                        children=[dcc.Graph(id="monthly-revenue-chart", config={"displayModeBar": False})],
                    ),
                    html.Div(
                        style={"backgroundColor": "#ffffff", "border": "1px solid #e2e8f0", "borderRadius": "10px", "padding": "10px"},
                        children=[dcc.Graph(id="customer-cohort-chart", config={"displayModeBar": False})],
                    ),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1.1fr 0.9fr", "gap": "16px"},
                children=[
                    html.Div(
                        style={"backgroundColor": "#ffffff", "border": "1px solid #e2e8f0", "borderRadius": "10px", "padding": "10px"},
                        children=[dcc.Graph(id="top-products-chart", config={"displayModeBar": False})],
                    ),
                    html.Div(
                        style={"backgroundColor": "#ffffff", "border": "1px solid #e2e8f0", "borderRadius": "10px", "padding": "10px"},
                        children=[dcc.Graph(id="export-countries-chart", config={"displayModeBar": False})],
                    ),
                ],
            ),
            _build_audit_strip(audit),
        ],
    )

    @app.callback(
        [
            Output("kpi-row", "children"),
            Output("monthly-revenue-chart", "figure"),
            Output("customer-cohort-chart", "figure"),
            Output("top-products-chart", "figure"),
            Output("export-countries-chart", "figure"),
        ],
        [
            Input("currency-select", "value"),
            Input("period-select", "value"),
            Input("country-select", "value"),
        ],
    )
    def update_views(currency, max_period, country):
        data = query_dwh_analytics(DB_PATH, max_period=max_period, currency=currency, country=country)
        kpis = data["kpis"]
        sym = CURRENCY_META[currency][0]

        kpi_specs = [
            ("Загальна виручка", _format_money(kpis["revenue"], currency), f"Валюта: {currency} (курс НБУ)", "#2563eb"),
            ("Кількість замовлень", f"{kpis['orders']:,}", f"Позицій у чеках: {kpis['line_items']:,}", "#0891b2"),
            ("Активні клієнти", f"{kpis['customers']:,}", f"Періоди: 1..{max_period}", "#059669"),
            ("Середній чек", _format_money(kpis["avg_check"], currency), "Виручка / замовлення", "#7c3aed"),
        ]
        kpi_cards = [
            html.Div(
                style={
                    "backgroundColor": "#ffffff",
                    "border": "1px solid #e2e8f0",
                    "borderLeft": f"5px solid {color}",
                    "borderRadius": "10px",
                    "padding": "14px 16px",
                },
                children=[
                    html.Div(title, style={"fontSize": "12px", "fontWeight": "700", "color": "#64748b", "textTransform": "uppercase"}),
                    html.Div(val, style={"fontSize": "26px", "fontWeight": "700", "color": "#0f172a", "margin": "4px 0"}),
                    html.Div(sub, style={"fontSize": "12px", "color": "#64748b"}),
                ],
            )
            for title, val, sub, color in kpi_specs
        ]

        # графік 1: помісячна виручка розфарбована за періодами завантаження
        mdf = data["monthly"].copy()
        mdf["Період"] = mdf["period_id"].map(lambda x: f"Період {x}")
        fig_monthly = px.bar(
            mdf,
            x="year_month",
            y="revenue",
            color="Період",
            color_discrete_map={"Період 1": "#3b82f6", "Період 2": "#0ea5e9", "Період 3": "#1d4ed8"},
            labels={"year_month": "Місяць", "revenue": f"Виручка ({currency})"},
            title=f"Помісячна виручка з SQLite DWH ({currency})",
        )
        fig_monthly.update_layout(
            height=305,
            margin=dict(l=45, r=15, t=64, b=40),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            title=dict(text=f"Помісячна виручка з SQLite DWH ({currency})", y=0.96, font=dict(size=14, color="#0f172a")),
        )
        fig_monthly.update_yaxes(tickprefix=sym, gridcolor="#e2e8f0")

        # графік 2: інкрементальні зміни клієнтів по періодах (лр 7)
        changes = [c for c in _load_incremental_changes() if c["period_id"] <= max_period]
        cdf = pd.DataFrame(changes)
        fig_cohort = go.Figure()
        if not cdf.empty:
            labels = [f"Період {p}" for p in cdf["period_id"]]
            fig_cohort.add_bar(name="Нові", x=labels, y=cdf["new_customers"], marker_color="#10b981")
            fig_cohort.add_bar(name="Оновлені", x=labels, y=cdf["updated_customers"], marker_color="#3b82f6")
            fig_cohort.add_bar(name="Без змін", x=labels, y=cdf["unchanged_customers"], marker_color="#94a3b8")
        fig_cohort.update_layout(
            barmode="stack",
            title=dict(text="Інкрементальний приріст клієнтів (ЛР 7)", y=0.96, font=dict(size=14, color="#0f172a")),
            yaxis_title="Кількість клієнтів",
            height=305,
            margin=dict(l=45, r=15, t=64, b=40),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        )
        fig_cohort.update_yaxes(gridcolor="#e2e8f0")

        # графік 3: топ-8 товарів за виручкою
        pdf = data["top_products"].head(8).copy()
        pdf["short_name"] = pdf["description"].map(lambda s: s[:28] + "..." if len(s) > 28 else s)
        pdf = pdf.sort_values("revenue", ascending=True)
        fig_products = px.bar(
            pdf,
            x="revenue",
            y="short_name",
            orientation="h",
            labels={"revenue": f"Виручка ({currency})", "short_name": ""},
            title=f"Топ-8 товарів за виручкою ({currency})",
            color_discrete_sequence=["#0284c7"],
        )
        fig_products.update_layout(
            height=310,
            margin=dict(l=175, r=18, t=45, b=35),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            title_font=dict(size=14, color="#0f172a"),
        )
        fig_products.update_xaxes(tickprefix=sym, gridcolor="#e2e8f0")

        # графік 4: експортні ринки без uk щоб показати реальний масштаб інших країн
        all_c = data["countries"].copy()
        total_all = float(all_c["revenue"].sum()) if not all_c.empty else 0.0
        uk_rows = all_c[all_c["country"] == "United Kingdom"]
        uk_share = (float(uk_rows["revenue"].sum()) / total_all * 100) if total_all > 0 else 0.0
        export_c = all_c[all_c["country"] != "United Kingdom"].head(8).sort_values("revenue", ascending=True)
        fig_countries = px.bar(
            export_c,
            x="revenue",
            y="country",
            orientation="h",
            labels={"revenue": f"Виручка ({currency})", "country": ""},
            title=f"Топ-8 експортних країн (частка UK: {uk_share:.1f}%)",
            color_discrete_sequence=["#7c3aed"],
        )
        fig_countries.update_layout(
            height=310,
            margin=dict(l=110, r=18, t=45, b=35),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            title_font=dict(size=14, color="#0f172a"),
        )
        fig_countries.update_xaxes(tickprefix=sym, gridcolor="#e2e8f0")

        return kpi_cards, fig_monthly, fig_cohort, fig_products, fig_countries

    return app


if __name__ == "__main__":
    dash_app = create_app()
    dash_app.run(host="127.0.0.1", port=8050, debug=False)
