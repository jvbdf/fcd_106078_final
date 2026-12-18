#streamlit run dashboard.py

import json
from pathlib import Path

import pandas as pd

from src.clean import (load_processed_table, TECHNOLOGY_GROUPS,
                       VOLTAGE_GROUPS, POWER_GROUPS, FLOW_POWER_LABELS)
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.eda import (spatial_reference, summarize_upac_temporal,
                     summarize_energy_temporal, summarize_seasonality,
                     summarize_stock_flow, summarize_community_temporal,
                     classify_voltage_profile)
from src.indicators import paired_ratio, ordered_panel, lag, reported_energy, annual_indicators

PAGES = ["Overview", "UPAC", "Injection", "New Installations", "Communities",
         "Consumption", "Data Quality", "Data Explorer"]
COLORS = {"UPAC": "#0D9488", "Injection": "#2563EB", "New Installations": "#D97706",
          "Communities": "#7C3AED", "Consumption": "#64748B", "Quality": "#64748B"}
LABELS = {
    "upac_count": "UPAC installations", "capacity_mw": "Installed capacity (MW)",
    "offset_pct": "Grid injection offset (%)", "grid_injection_offset_pct": "Monthly offset (%)",
    "offset_12m_pct": "Trailing 12-month offset (%)", "injection_gwh": "Injected energy (GWh)",
    "consumption_gwh": "Billed consumption (GWh)", "reported_processes": "Reported processes",
    "matched_stock_change": "Matched stock change", "matched_processes": "Matched processes",
    "flow_coverage_pct": "Flow coverage (%)", "relative_adoption_velocity_pct": "Relative adoption velocity (%)",
    "reported_count": "Reported count", "municipalities_first_observed": "First observed",
    "municipalities_ever_observed": "Ever observed", "consumption_lv_share_pct": "Low voltage share (%)",
    "upac_installation_density": "Installation density (UPAC/GWh)",
    "upac_mean_capacity_kw": "Average system size (kW/UPAC)", "consumption_lv_kwh": "Low voltage",
    "consumption_mv_hv_ehv_kwh": "MV/HV/EHV", "community_reported_count": "Reported ACC/CER count",
    "new_installations": "Completed processes", "upac_capacity_kw": "Installed capacity (kW)",
    "injection_kwh": "Injected energy (kWh)", "consumption_kwh": "Billed consumption (kWh)"
}
DEFINITIONS = {
    "municipality_code": ("Code", "Municipal identifier; preserve leading zeros."),
    "period": ("Month", "Monthly observation period."),
    "municipality_name": ("Name", "Municipality name from the harmonized reference."),
    "district_code": ("Code", "District identifier; preserve leading zeros."),
    "district_name": ("Name", "District name from the harmonized reference."),
    "region": ("Category", "Custom district-based analytical region (D14)."),
    "technology": ("Category", "Technology as reported in the UPAC source."),
    "voltage_level": ("Category", "Published voltage grouping; definitions depend on the dataset."),
    "power_bracket": ("kW interval", "Reported UPAC installed-power category."),
    "connection_power_bracket": ("kW interval", "Derived connection-power bracket for completed processes."),
    "parish_code": ("Code", "Published parish identifier; may include nonstandard codes."),
    "parish_name": ("Name", "Reported parish name."),
    "community_type": ("Category", "Published ACC or CER type."),
    "upac_count": ("Installations", "Accumulated UPAC stock at the end of the month; do not sum across months."),
    "upac_capacity_kw": ("kW", "Installed UPAC capacity at month end."),
    "injection_kwh": ("kWh", "Energy injected into the grid; not total generation."),
    "injection_capacity_kw": ("kW", "Reported capacity of injecting UPAC."),
    "consumption_kwh": ("kWh", "Billed consumption; excludes unobserved behind-the-meter consumption."),
    "consumption_lv_kwh": ("kWh", "Reported low-voltage consumption; not exclusively residential."),
    "consumption_mv_hv_ehv_kwh": ("kWh", "Reported medium, high and extra-high voltage consumption."),
    "new_installations": ("Processes", "Completed connection processes; missing is not zero or processing time."),
    "community_reported_count": ("Reported counts", "Published ACC/CER counts; not necessarily unique communities."),
    "acc_count": ("Reported counts", "Published collective self-consumption counts."),
    "cer_count": ("Reported counts", "Published renewable energy community counts."),
    "connection_power_kw": ("kW", "Connection power of completed processes, not installed capacity."),
    "grid_injection_offset_pct": ("%", "Injected energy / billed consumption × 100; not self-sufficiency."),
    "upac_installation_density": ("UPAC/GWh", "End-period stock / 12 months of billed consumption in GWh."),
    "upac_mean_capacity_kw": ("kW/UPAC", "Installed capacity / number of installations."),
    "consumption_lv_share_pct": ("%", "LV / (LV + MV/HV/EHV) × 100, on valid matched profiles.")
}


def search_catalog(geography):
    catalog = {
        f"Page: {p}": {"page": p}
        for p in PAGES
    }

    indicators = {
        "UPAC installations": "UPAC",
        "Installed capacity": "UPAC",
        "Average system size": "UPAC",
        "Installation density": "UPAC",
        "Injected energy": "Injection",
        "Grid injection offset": "Injection",
        "Injection intensity": "Injection",
        "Completed processes": "New Installations",
        "Stock-flow residual": "New Installations",
        "ACC": "Communities",
        "CER": "Communities",
        "Billed consumption": "Consumption",
        "Low voltage share": "Consumption",
        "Masking impact": "Data Quality",
        "Missing values": "Data Quality",
        "Data dictionary": "Data Explorer"
    }

    catalog.update({
        f"Indicator: {k}": {"page": v}
        for k, v in indicators.items()
    })

    for region in sorted(geography["region"].unique()):
        catalog[f"Region: {region}"] = {
            "page": "Overview",
            "region": region,
            "district": None,
            "municipality": None
        }

    districts = geography.drop_duplicates("district_code")

    for row in districts.itertuples():
        label = f"District: {row.district_name} ({row.district_code})"

        catalog[label] = {
            "page": "Overview",
            "region": row.region,
            "district": row.district_code,
            "municipality": None
        }

    for row in geography.itertuples():
        label = f"Municipality: {row.municipality_name} ({row.municipality_code})"

        catalog[label] = {
            "page": "Overview",
            "region": row.region,
            "district": row.district_code,
            "municipality": row.municipality_code
        }

    return catalog


def apply_search(state, catalog, choice):
    state.update(catalog[choice])


def load_dashboard_data():
    panel = load_processed_table()
    geography = spatial_reference(panel)

    panel = panel.merge(
        geography[["municipality_code", "region"]],
        on="municipality_code",
        validate="many_to_one"
    )

    return panel, geography


def filter_geography(data, region=None, district=None, municipality=None):
    for column, value in [
        ("region", region),
        ("district_code", district),
        ("municipality_code", municipality)
    ]:
        if value is not None:
            data = data[data[column].eq(value)]

    return data.copy()


def filter_period(data, start, end):
    start = pd.Period(start, freq="M")
    end = pd.Period(end, freq="M")

    if start > end:
        raise ValueError("Invalid period range")

    return data[data["period"].between(start, end)].copy()


def overview_summary(data):
    if data.empty:
        raise ValueError("Empty dashboard selection")

    last = data[data["period"].eq(data["period"].max())]

    offset = paired_ratio(
        data, "injection_kwh", "consumption_kwh", 100
    )

    return {
        "upac_count": last["upac_count"].sum(min_count=1),

        "capacity_mw": (
            last["upac_capacity_kw"].sum(min_count=1) / 1000
        ),

        "injection_gwh": (
            data["injection_kwh"].sum(min_count=1) / 1e6
        ),

        "offset_pct": offset["ratio"],

        "offset_coverage_pct": offset["coverage_pct"],

        "community_count": (
            last["community_reported_count"].sum(min_count=1)
        ),

        "community_observed": (
            last["community_reported_count"].notna().sum()
        ),

        "municipalities": last["municipality_code"].nunique()
    }


def municipal_ranking(data):
    rows = []

    for (code, name), part in data.groupby([
        "municipality_code", "municipality_name"
    ]):
        row = overview_summary(part)

        rows.append({
            "municipality_code": code,
            "municipality_name": name,
            "upac_count": row["upac_count"],
            "capacity_mw": row["capacity_mw"],
            "offset_pct": row["offset_pct"],
            "offset_coverage_pct": row["offset_coverage_pct"]
        })

    return pd.DataFrame(rows)


def overview_series(history, start, end):
    upac = summarize_upac_temporal(history)
    energy = summarize_energy_temporal(history)

    return (
        filter_period(upac, start, end),
        filter_period(energy, start, end)
    )


def display_value(value, decimals=0, suffix=""):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}{suffix}"


def last_stock(data):
    return data[data["period"].eq(data["period"].max())]


def stock_composition(data, mapping, measure):
    if measure not in ("count", "capacity_kw"):
        raise ValueError("Invalid stock measure")

    last = last_stock(data)

    return pd.DataFrame([
        {
            "category": "Unknown" if label == "nan" else label,
            "value": last[f"{prefix}_{measure}"].sum(min_count=1)
        }
        for label, prefix in mapping.items()
    ])


def installation_density(history, end):
    end = pd.Period(end, freq="M")

    window = filter_period(
        history, end - 11, end
    )

    expected = 12 * history["municipality_code"].nunique()

    if (
        len(window) != expected
        or window["consumption_kwh"].isna().any()
    ):
        return float("nan")

    consumption = window["consumption_kwh"].sum() / 1e6

    count = last_stock(window)["upac_count"].sum(min_count=1)

    return count / consumption if consumption > 0 else float("nan")


def flow_series(history, start, end):
    history = ordered_panel(history)

    history["upac_stock_change"] = (
        history["upac_count"]
        - lag(history, "upac_count", 1)
    )

    return filter_period(
        summarize_stock_flow(history), start, end
    )


def community_series(history, start, end):
    through_end = history[
        history["period"].le(pd.Period(end, freq="M"))
    ]

    temporal, reporting = summarize_community_temporal(
        through_end
    )

    return filter_period(
        temporal, start, end
    ), reporting


# Shared calculations

def period_presets(periods):
    periods = sorted(pd.PeriodIndex(periods, freq="M").unique())
    presets = {str(y): (f"{y}-01", f"{y}-12")
               for y in sorted({p.year for p in periods})
               if sum(p.year == y for p in periods) == 12}
    presets["All data"] = (str(periods[0]), str(periods[-1]))
    if len(periods) >= 12 and periods[-12] == periods[-1] - 11:
        presets["Latest 12 months"] = (str(periods[-12]), str(periods[-1]))
    return presets


def previous_period(history, start, end):
    """Equivalent months of the previous year, with all selected municipal keys."""
    start, end = pd.Period(start, freq="M"), pd.Period(end, freq="M")
    current = filter_period(history, start, end)
    previous = filter_period(history, start - 12, end - 12)
    expected = current.assign(period=current["period"] - 12)[["municipality_code", "period"]]
    actual = previous[["municipality_code", "period"]]
    if current.empty or actual.duplicated().any() or expected.duplicated().any():
        return previous.iloc[:0]
    if set(expected.itertuples(index=False, name=None)) != set(actual.itertuples(index=False, name=None)):
        return previous.iloc[:0]
    return previous


def overview_deltas(history, start, end):
    current = filter_period(history, start, end)
    previous = previous_period(history, start, end)
    if previous.empty:
        return {}
    a, b = overview_summary(current), overview_summary(previous)
    deltas = {}
    for key, column in [("upac_count", "upac_count"), ("capacity_mw", "upac_capacity_kw"),
                        ("injection_gwh", "injection_kwh")]:
        left = current if key == "injection_gwh" else last_stock(current)
        right = previous if key == "injection_gwh" else last_stock(previous)
        if left[column].notna().all() and right[column].notna().all() and b[key] > 0:
            deltas[key] = f"{100 * (a[key] / b[key] - 1):+.1f}% YoY"
    if a["offset_coverage_pct"] == b["offset_coverage_pct"] == 100:
        deltas["offset_pct"] = f"{a['offset_pct'] - b['offset_pct']:+.3f} p.p. YoY"
    return deltas


def voltage_summary(data):
    """Paired reported voltage groups; no substitution of missing groups with zero."""
    lv, hv = data["consumption_lv_kwh"], data["consumption_mv_hv_ehv_kwh"]
    valid = lv.notna() & hv.notna() & lv.ge(0) & hv.ge(0) & (lv + hv).gt(0)
    paired = data.loc[valid]
    total = paired["consumption_lv_kwh"].sum(min_count=1) + paired["consumption_mv_hv_ehv_kwh"].sum(min_count=1)
    share = 100 * paired["consumption_lv_kwh"].sum(min_count=1) / total if pd.notna(total) and total > 0 else float("nan")
    return {"lv_share": share, "coverage": 100 * valid.mean() if len(data) else float("nan")}


def annual_selection(history, start, end):
    """Use complete calendar years only, as in D13 and D15."""
    data = annual_indicators(filter_period(history, start, end))
    if data.empty:
        return data
    geography = history[["municipality_code", "municipality_name", "region"]].drop_duplicates()
    return data.merge(geography, on="municipality_code", validate="many_to_one")


def seasonal_heatmap(energy):
    data = energy.copy()
    data["year"] = data["period"].dt.year
    data["month"] = data["period"].dt.month
    data["offset"] = data["grid_injection_offset_pct"].where(data["offset_coverage_pct"].eq(100))
    return data.pivot(index="year", columns="month", values="offset").reindex(columns=range(1, 13))


def comparison_options(panel, history):
    """Parent geographies use the full panel, not the current filtered subset."""
    options = {}
    for key, label in [("district_code", "District"), ("region", "Region")]:
        values = history[key].unique()
        if len(values) == 1:
            reference = panel[panel[key].eq(values[0])]
            if reference["municipality_code"].nunique() > history["municipality_code"].nunique():
                options[label] = reference
    if panel["municipality_code"].nunique() > history["municipality_code"].nunique():
        options["Mainland Portugal"] = panel
    return options


def masking_selection(panel, history, special, dataset, start, end):
    """Only include special records when the selection covers whole districts."""
    codes = set(history["municipality_code"])
    if codes == set(panel["municipality_code"]):
        records = special
    else:
        districts = set(history["district_code"])
        reference = panel[panel["district_code"].isin(districts)]
        if codes != set(reference["municipality_code"]):
            return pd.DataFrame()
        district_col = "codigo_distrito" if dataset == "injection" else "coddistrito"
        records = special[special["geographic_scope"].eq("district_masked") & special[district_col].isin(districts)]
    return filter_period(reported_energy(history, records, dataset), start, end)


def filter_explorer(data, query):
    if not query.strip():
        return data
    text = query.strip()
    matches = pd.Series(False, index=data.index)
    for column in data.columns:
        matches |= data[column].astype("string").str.contains(text, case=False, regex=False, na=False)
    return data.loc[matches]


def data_dictionary(data):
    rows = []
    for col in data.columns:
        unit, description = DEFINITIONS.get(col, ("—", "See preparation.md and indicators.md for the source definition."))
        if col not in DEFINITIONS:
            if col.endswith("_observed"):
                description = "Observation or coverage field; see preparation.md for its exact definition."
            elif col.startswith("upac_") and col.endswith("_capacity_kw"):
                unit, description = "kW", "Month-end installed capacity in the named UPAC subgroup."
            elif col.startswith("upac_") and col.endswith("_count"):
                unit, description = "Installations", "Month-end installation count in the named UPAC subgroup or quality category."
            elif col.startswith("flow_power_") and col.endswith("_count"):
                unit, description = "Processes", "Completed processes in the named connection-power category."
            elif col.endswith("_kwh"):
                unit, description = "kWh", "Energy measure for the named subgroup or quality category. See preparation.md."
            elif col.endswith("_capacity_kw"):
                unit, description = "kW", "Reported capacity for the named subgroup. See preparation.md."
            elif col.endswith("_rows"):
                unit, description = "Rows", "Number of source rows matching the named quality condition."
        rows.append({"Column": col, "Type": str(data[col].dtype), "Unit": unit,
                     "Definition": description, "Missing (%)": 100 * data[col].isna().mean()})
    return pd.DataFrame(rows)


# Presentation helpers

def chart(st, fig, height=350):
    fig.update_layout(height=height, margin=dict(l=12, r=12, t=48, b=70),
                      font=dict(family="Arial, sans-serif", size=13),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
                      hovermode="closest")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def metrics(st, items, columns=3):
    for i in range(0, len(items), columns):
        for col, item in zip(st.columns(columns), items[i:i+columns]):
            label, value, delta, help_text = item
            with col.container(border=True):
                st.metric(label, value, delta=delta, help=help_text, delta_color="off")


def monthly_chart(st, px, data, columns, title, unit, color="UPAC"):
    names = [columns] if isinstance(columns, str) else columns
    plot = data[["period", *names]].copy()
    plot["period"] = plot["period"].dt.to_timestamp()
    plot = plot.rename(columns=LABELS)
    fig = px.line(plot, x="period", y=[LABELS.get(c, c) for c in names],
                  title=title, labels={"period": "Month", "value": unit, "variable": "Measure"},
                  color_discrete_sequence=[COLORS.get(color, COLORS["UPAC"]), "#2563EB" if color != "Injection" else "#64748B", "#D97706", "#7C3AED", "#0D9488" if color != "UPAC" else "#64748B"], markers=True)
    fig.update_traces(connectgaps=False)
    chart(st, fig)


def ranking_table(st, data, key, metric=None):
    labels = {"upac_count": "UPAC installations", "capacity_mw": "Installed capacity (MW)",
              "offset_pct": "Grid injection offset (%)"}
    if metric is None:
        metric = st.selectbox("Rank by", list(labels), format_func=labels.get, key=f"{key}_metric")
    limit = st.selectbox("Show municipalities", [10, 20, "All"], key=f"{key}_limit")
    ranked = municipal_ranking(data).sort_values(metric, ascending=False, na_position="last")
    if limit != "All":
        ranked = ranked.head(limit)
    st.dataframe(ranked.rename(columns=LABELS), hide_index=True, width="stretch")


def geography_chart(st, px, data, measure, title, color):
    # Use the finest informative geographic level within the selection.
    level = "region" if data["region"].nunique() > 1 else (
        "district_name" if data["district_name"].nunique() > 1 else "municipality_name")
    values = data.groupby(level)[measure].sum(min_count=1).reset_index()
    values = values.sort_values(measure, ascending=False).head(20).sort_values(measure)
    chart(st, px.bar(values, x=measure, y=level, orientation="h", title=title + f" by {level.replace('_name', '')}",
                     labels={measure: LABELS.get(measure, measure), level: ""}, color_discrete_sequence=[COLORS[color]]))


def show_comparison(st, px, panel, history, start, end):
    options = comparison_options(panel, history)
    if not options:
        st.caption("Select a smaller geography to compare it with a parent geography.")
        return
    with st.expander("Compare with a reference geography"):
        choices = list(options)
        if history["municipality_code"].nunique() == 1:
            choices.append("Another municipality")
        reference = st.selectbox("Reference", choices, key="compare_reference")
        if reference == "Another municipality":
            available = panel.loc[~panel["municipality_code"].isin(history["municipality_code"].unique()), ["municipality_code", "municipality_name"]].drop_duplicates().set_index("municipality_code")["municipality_name"].to_dict()
            code = st.selectbox("Comparison municipality", sorted(available, key=available.get), format_func=lambda c: f"{available[c]} ({c})")
            reference_data = panel[panel["municipality_code"].eq(code)]
            reference = available[code]
        else:
            reference_data = options[reference]
        measures = {"grid_injection_offset_pct": "Grid injection offset (%)",
                    "upac_mean_capacity_kw": "Average system size (kW/UPAC)",
                    "upac_installation_density": "Installation density (UPAC/GWh)"}
        measure = st.selectbox("Normalized indicator", list(measures), format_func=measures.get)
        frames = []
        for name, part in [("Selected geography", history), (reference, reference_data)]:
            if measure == "grid_injection_offset_pct":
                values = summarize_energy_temporal(part)
            elif measure == "upac_mean_capacity_kw":
                values = summarize_upac_temporal(part)
            else:
                values = summarize_upac_temporal(part)[["period"]]
                values[measure] = [installation_density(part, p) for p in values["period"]]
            values = filter_period(values, start, end)
            frames.append(values[["period", measure]].assign(Geography=name))
        combined = pd.concat(frames, ignore_index=True)
        combined["period"] = combined["period"].dt.to_timestamp()
        chart(st, px.line(combined, x="period", y=measure, color="Geography", markers=True,
                         labels={"period": "Month", measure: measures[measure]}, title=measures[measure] + " comparison"))
        st.caption("Parent references include the selected geography. Ratios use matched observations or complete trailing consumption; comparisons are descriptive, not independent control groups.")


def show_overview(st, px, history, data, start, end, panel):
    s = overview_summary(data)
    d = overview_deltas(history, start, end)
    metrics(st, [
        ("UPAC installations", display_value(s["upac_count"]), d.get("upac_count"), "Stock at the final selected month."),
        ("Installed capacity", display_value(s["capacity_mw"], 2, " MW"), d.get("capacity_mw"), "Capacity at the final selected month."),
        ("Injected energy", display_value(s["injection_gwh"], 2, " GWh"), d.get("injection_gwh"), "Sum of reported energy in the interval."),
        ("Grid injection offset", display_value(s["offset_pct"], 3, "%"), d.get("offset_pct"), DEFINITIONS["grid_injection_offset_pct"][1]),
        ("Reported ACC/CER count", display_value(s["community_count"]), None, DEFINITIONS["community_reported_count"][1]),
        ("Municipalities", display_value(s["municipalities"]), None, "Selected geography.")])
    st.caption(f"Stocks: {end} · Offset coverage: {s['offset_coverage_pct']:.1f}% · Community reporting: {s['community_observed']}/{s['municipalities']} municipalities at end of period. YoY compares the equivalent months one year earlier.")
    upac, energy = overview_series(history, start, end)
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, upac, "upac_count", "UPAC stock", "Installations")
    with right:
        monthly_chart(st, px, energy, ["grid_injection_offset_pct", "offset_12m_pct"], "Grid injection offset", "%", "Injection")
    last = last_stock(data).assign(capacity_mw=lambda x: x["upac_capacity_kw"] / 1000)
    geography_chart(st, px, last, "capacity_mw", "Installed capacity", "UPAC")
    show_comparison(st, px, panel, history, start, end)
    st.subheader("Municipal ranking")
    ranking_table(st, data, "overview")


def show_upac(st, px, history, data, start, end, panel):
    s = overview_summary(data)
    d = overview_deltas(history, start, end)
    count, capacity = s["upac_count"], s["capacity_mw"]
    mean = capacity * 1000 / count if pd.notna(count) and count > 0 else float("nan")
    metrics(st, [
        ("Installations", display_value(count), d.get("upac_count"), "End-period stock."),
        ("Installed capacity", display_value(capacity, 2, " MW"), d.get("capacity_mw"), "End-period stock."),
        ("Average system size", display_value(mean, 2, " kW"), None, DEFINITIONS["upac_mean_capacity_kw"][1]),
        ("Installation density", display_value(installation_density(history, end), 2, " UPAC/GWh"), None, DEFINITIONS["upac_installation_density"][1])], 4)
    upac = filter_period(summarize_upac_temporal(history), start, end)
    upac["capacity_mw"] = upac["upac_capacity_kw"] / 1000
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, upac, "upac_count", "UPAC installations", "Installations")
    with right:
        monthly_chart(st, px, upac, "capacity_mw", "Installed capacity", "MW")
    st.subheader("Stock composition")
    dimension = st.radio("Breakdown", ["Technology", "Voltage level", "Power bracket"], horizontal=True)
    measure = st.radio("Measure", ["count", "capacity_kw"], format_func=lambda x: {"count":"Installation count", "capacity_kw":"Installed capacity"}[x], horizontal=True)
    mapping = {"Technology": TECHNOLOGY_GROUPS, "Voltage level": VOLTAGE_GROUPS, "Power bracket": POWER_GROUPS}[dimension]
    composition = stock_composition(data, mapping, measure)
    unit = "Installations" if measure == "count" else "MW"
    if measure == "capacity_kw":
        composition["value"] /= 1000
    chart(st, px.bar(composition.sort_values("value"), x="value", y="category", orientation="h", title=f"{dimension} — {end}",
                     labels={"value": unit, "category": ""}, color_discrete_sequence=[COLORS["UPAC"]]))
    with st.expander("Capacity and injected energy — municipal association"):
        annual = annual_selection(history, start, end)
        if annual.empty:
            st.info("Select at least one complete calendar year.")
        else:
            year = st.selectbox("Year", sorted(annual["year"].unique(), reverse=True), key="upac_scatter_year")
            sample = annual[annual["year"].eq(year)].copy()
            sample["capacity_mw"] = sample["upac_capacity_kw"] / 1000
            sample["injection_gwh"] = sample["injection_kwh"] / 1e6
            chart(st, px.scatter(sample, x="capacity_mw", y="injection_gwh", hover_name="municipality_name", color="region", labels=LABELS,
                                 title="December capacity and annual injection"))
            st.caption("Descriptive association between a December stock and an annual flow; not efficiency.")
    ranking_table(st, data, "upac", "upac_count")


def show_injection(st, px, history, data, start, end, panel):
    import plotly.graph_objects as go
    s = overview_summary(data)
    d = overview_deltas(history, start, end)
    intensity = paired_ratio(data, "injection_kwh", "injection_capacity_kw")
    metrics(st, [("Injected energy", display_value(s["injection_gwh"], 2, " GWh"), d.get("injection_gwh"), "Reported flow."),
                 ("Grid injection offset", display_value(s["offset_pct"], 3, "%"), d.get("offset_pct"), DEFINITIONS["grid_injection_offset_pct"][1]),
                 ("Injection intensity", display_value(intensity["ratio"], 2, " kWh/kW-month"), None, "Energy / summed reported injecting capacity. Not capacity factor.")])
    st.caption(f"Offset coverage: {s['offset_coverage_pct']:.1f}% · Intensity coverage: {intensity['coverage_pct']:.1f}%")
    energy = filter_period(summarize_energy_temporal(history), start, end)
    energy["injection_gwh"] = energy["injection_kwh"] / 1e6
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, energy, "injection_gwh", "Injected energy", "GWh", "Injection")
    with right:
        monthly_chart(st, px, energy, ["grid_injection_offset_pct", "offset_12m_pct"], "Grid injection offset", "%", "Injection")
    heat = seasonal_heatmap(energy)
    fig = go.Figure(go.Heatmap(z=heat.astype(float).to_numpy(), x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                               y=heat.index.astype(str).tolist(), colorscale="Blues", colorbar=dict(title="Offset (%)"), hoverongaps=False,
                               hovertemplate="%{y} %{x}: %{z:.3f}%<extra></extra>"))
    fig.update_layout(title="Monthly grid injection offset", yaxis=dict(type="category"))
    chart(st, fig, 260)
    st.caption("Blank cells indicate months outside the selection or incomplete paired coverage.")
    profiles, _, _, _ = summarize_seasonality(energy)
    profile = profiles[profiles["variable"].eq("grid_injection_offset_pct")]
    if profile.empty:
        st.info("No complete eligible years for the seasonal profile.")
    else:
        fig = go.Figure()
        fig.add_scatter(x=profile["month"], y=profile["index_min"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=profile["month"], y=profile["index_max"], line=dict(width=0), fill="tonexty", fillcolor="rgba(37,99,235,0.15)", name="Observed range")
        fig.add_scatter(x=profile["month"], y=profile["index"], mode="lines+markers", line=dict(color=COLORS["Injection"]), name="Mean normalized profile")
        fig.update_layout(title="Normalized seasonal offset", xaxis_title="Month", yaxis_title="Index (annual mean = 100)")
        chart(st, fig)
        rows = []
        for region, part in data.groupby("region"):
            _, _, amp, _ = summarize_seasonality(summarize_energy_temporal(part))
            rows.append(amp.assign(region=region))
        amp = pd.concat(rows, ignore_index=True).query("variable == 'grid_injection_offset_pct'").dropna(subset=["amplitude_pct"])
        if not amp.empty:
            chart(st, px.bar(amp.sort_values("amplitude_pct"), x="amplitude_pct", y="region", orientation="h", hover_data=["years"], title="Regional seasonal amplitude", labels={"amplitude_pct": "Amplitude (%)", "region": "Region"}, color_discrete_sequence=[COLORS["Injection"]]))
        st.caption("Observed range across eligible complete years; not a confidence interval.")
    show_comparison(st, px, panel, history, start, end)
    ranking_table(st, data, "injection", "offset_pct")


def show_new_installations(st, px, history, data, start, end, panel):
    series = flow_series(history, start, end)
    metrics(st, [("Reported completed processes", display_value(data["new_installations"].sum(min_count=1)), None, DEFINITIONS["new_installations"][1]),
                 ("Flow coverage", display_value(100 * data["new_installations"].notna().mean(), 1, "%"), None, "Observed municipality-months / selected municipality-months."),
                 ("Matched stock change", display_value(series["matched_stock_change"].sum(min_count=1)), None, "Stock changes restricted to rows with observed flows and previous stock.")])
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, series, "reported_processes", "Reported processes", "Processes", "New Installations")
    with right:
        monthly_chart(st, px, series, ["matched_stock_change", "matched_processes"], "Stock-flow comparison", "Count", "New Installations")
    residual = series.assign(period=series["period"].dt.to_timestamp(),
                             Sign=series["stock_flow_residual"].map(lambda v: "Negative" if v < 0 else "Non-negative", na_action="ignore"))
    left, right = st.columns(2)
    with left:
        fig = px.bar(residual.dropna(subset=["stock_flow_residual"]), x="period", y="stock_flow_residual", color="Sign", title="Matched stock-flow residual",
                     color_discrete_map={"Negative":"#DC2626", "Non-negative":COLORS["UPAC"]}, labels={"stock_flow_residual":"Residual (count)", "period":"Month"})
        fig.add_hline(y=0, line_dash="dot")
        chart(st, fig)
    with right:
        monthly_chart(st, px, series, "flow_coverage_pct", "Flow coverage", "%", "Quality")
    st.caption("Residual = matched stock change − matched processes. A negative residual is not necessarily a data error.")
    keys = FLOW_POWER_LABELS + ["zero", "unknown"]
    labels = ["(0, 4]", "(4, 20.7]", "(20.7, 30]", "(30, 1000]", ">1000", "Zero", "Unknown"]
    composition = pd.DataFrame([{"bracket": label, "processes": data[f"flow_power_{key}_count"].sum(min_count=1)} for key, label in zip(keys, labels)])
    chart(st, px.bar(composition, x="bracket", y="processes", title="Connection power brackets (kW)",
                     labels={"bracket":"Connection power", "processes":"Reported processes"}, color_discrete_sequence=[COLORS["New Installations"]]))
    with st.expander("Relative adoption velocity"):
        monthly_chart(st, px, series, "relative_adoption_velocity_pct", "Processes per 100 previous UPAC", "%", "New Installations")
        st.caption("Matched monthly processes / previous stock × 100. Not administrative processing time.")
        st.dataframe(series[["period", "velocity_coverage_pct"]].assign(period=lambda x: x["period"].astype(str)), hide_index=True)
    ranking = data.groupby(["municipality_code", "municipality_name"])["new_installations"].agg(
        reported_processes=lambda s: s.sum(min_count=1), coverage_pct=lambda s: 100*s.notna().mean()).reset_index().sort_values("reported_processes", ascending=False)
    limit = st.selectbox("Show municipalities", [10, 20, "All"], key="flow_limit")
    st.dataframe(ranking if limit == "All" else ranking.head(limit), hide_index=True, width="stretch")


def show_communities(st, px, history, data, start, end, panel):
    category = st.radio("Community type", ["All", "ACC", "CER"], horizontal=True)
    series, reporting = community_series(history, start, end)
    series = series[series["community_type"].eq(category)]
    last = series.iloc[-1]
    metrics(st, [("Reported count", display_value(last["reported_count"]), None, DEFINITIONS["community_reported_count"][1]),
                 ("Municipalities observed", display_value(last["municipalities_observed"]), None, "Municipalities with a published record in the final month."),
                 ("Municipalities ever observed", display_value(last["municipalities_ever_observed"]), None, "Since the beginning of the snapshot until the selected end month.")])
    st.caption(f"As of {end}: {last['municipality_coverage_pct']:.1f}% of municipalities have published records in the final month.")
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, series, "reported_count", f"{category} reported counts", "Count", "Communities")
    with right:
        monthly_chart(st, px, series, ["municipalities_first_observed", "municipalities_ever_observed"], "First and cumulative municipal observations", "Municipalities", "Communities")
    count = {"All":"community_reported_count", "ACC":"acc_count", "CER":"cer_count"}[category]
    geography_chart(st, px, last_stock(data), count, f"{category} reported count — {end}", "Communities")
    reporting = reporting[reporting["community_type"].eq(category)].merge(history[["municipality_code", "municipality_name"]].drop_duplicates(), on="municipality_code", validate="one_to_one")
    reporting["first_observed_period"] = reporting["first_observed_period"].astype("string")
    st.dataframe(reporting, hide_index=True, width="stretch")
    st.caption("First published observation is not the creation date. No observation is not confirmed absence. Counts may repeat a community across parishes.")


def show_consumption(st, px, history, data, start, end, panel):
    profile = voltage_summary(data)
    share = profile["lv_share"]
    previous = previous_period(history, start, end)
    total = data["consumption_kwh"].sum(min_count=1)
    delta = None
    if not previous.empty and data["consumption_kwh"].notna().all() and previous["consumption_kwh"].notna().all():
        baseline = previous["consumption_kwh"].sum()
        if baseline > 0:
            delta = f"{100*(total/baseline-1):+.1f}% YoY"
    metrics(st, [("Billed consumption", display_value(total/1e6, 2, " GWh"), delta, DEFINITIONS["consumption_kwh"][1]),
                 ("Low voltage share", display_value(share, 2, "%"), None, DEFINITIONS["consumption_lv_share_pct"][1]),
                 ("MV/HV/EHV share", display_value(100-share, 2, "%"), None, "Complement of the paired LV share.")])
    st.caption(f"Voltage-pair coverage: {profile['coverage']:.1f}% of selected municipality-months. Shares use valid matched voltage observations.")
    energy = filter_period(summarize_energy_temporal(history), start, end)
    energy["consumption_gwh"] = energy["consumption_kwh"] / 1e6
    left, right = st.columns(2)
    with left:
        monthly_chart(st, px, energy, "consumption_gwh", "Billed consumption", "GWh", "Consumption")
    with right:
        if pd.notna(share):
            composition = pd.DataFrame({"Voltage":["Low voltage", "MV/HV/EHV"], "Share (%)":[share, 100-share]})
            chart(st, px.bar(composition, x="Share (%)", y="Voltage", orientation="h", title="Matched voltage composition",
                             color="Voltage", color_discrete_map={"Low voltage":COLORS["UPAC"], "MV/HV/EHV":COLORS["Injection"]}))
        else:
            st.info("No valid voltage pairs.")
    geography_chart(st, px, data.assign(consumption_gwh=data["consumption_kwh"]/1e6), "consumption_gwh", "Billed consumption", "Consumption")
    st.subheader("Municipal energy profiles")
    annual = annual_selection(history, start, end)
    if annual.empty:
        st.info("The D15 classification requires at least one complete calendar year in the selected interval.")
        return
    year = st.selectbox("Profile year", sorted(annual["year"].unique(), reverse=True))
    threshold = st.radio("Dominance threshold (%)", [50, 60, 70], horizontal=True)
    sample = annual[annual["year"].eq(year)].copy()
    sample["Profile"] = classify_voltage_profile(sample["consumption_lv_share_pct"], threshold)
    colors = {"LV-dominated":COLORS["UPAC"], "MV/HV/EHV-dominated":COLORS["Injection"], "Mixed":"#D97706", "Unavailable":"#94A3B8"}
    counts = sample["Profile"].value_counts().reindex(list(colors), fill_value=0).rename_axis("Profile").reset_index(name="Municipalities")
    left, right = st.columns(2)
    with left:
        chart(st, px.bar(counts, x="Municipalities", y="Profile", color="Profile", color_discrete_map=colors, orientation="h", title="Voltage profiles (D15)"))
    with right:
        outcome = st.selectbox("Compare adoption measure", ["upac_installation_density", "upac_mean_capacity_kw"], format_func=LABELS.get)
        fig = px.scatter(sample.dropna(subset=["consumption_lv_share_pct", outcome]), x="consumption_lv_share_pct", y=outcome,
                         color="Profile", color_discrete_map=colors, hover_name="municipality_name", labels=LABELS, title="Voltage profile and UPAC adoption")
        for boundary in sorted({threshold, 100-threshold}):
            fig.add_vline(x=boundary, line_dash="dot", line_color="#94A3B8")
        fig.update_xaxes(range=[0,100])
        chart(st, fig)
    st.dataframe(sample[["municipality_code", "municipality_name", "consumption_lv_share_pct", "upac_installation_density", "upac_mean_capacity_kw", "Profile"]].rename(columns=LABELS), hide_index=True, width="stretch")
    st.caption("Voltage is a proxy for consumption profiles, not an actual residential/industrial classification. Associations are descriptive.")


def show_quality(st, px, history, data, start, end, panel):
    measures = {"UPAC":"upac_count", "Injection":"injection_kwh", "Consumption":"consumption_kwh",
                "Completed processes":"new_installations", "Community reporting":"community_reported_count"}
    coverage = pd.DataFrame({"Dataset":list(measures), "Coverage (%)":[100*data[c].notna().mean() for c in measures.values()]})
    metrics(st, [("Selected municipality-months", display_value(len(data)), None, "Number of rows in the selected panel."),
                 ("Flow coverage", display_value(100*data["new_installations"].notna().mean(), 2, "%"), None, "Observed completed processes."),
                 ("Community reporting", display_value(100*data["community_reported_count"].notna().mean(), 2, "%"), None, "Publication coverage, not necessarily data quality failure.")])
    monthly = pd.DataFrame({label: data.groupby("period")[col].apply(lambda s: 100*s.notna().mean()) for label,col in measures.items()}).reset_index()
    left, right = st.columns(2)
    with left:
        fig = px.bar(coverage, x="Coverage (%)", y="Dataset", orientation="h", title="Observation coverage", color_discrete_sequence=[COLORS["Quality"]])
        fig.update_xaxes(range=[0,100])
        chart(st, fig)
    with right:
        monthly_chart(st, px, monthly, list(measures), "Monthly observation coverage", "%", "Quality")
    st.caption("Total injection and consumption coverage does not guarantee complete voltage detail. Absence of community reporting is not automatically an error.")
    st.subheader("Geographic masking")
    rows = []
    for dataset in ["injection", "consumption"]:
        special = load_processed_table(f"special/{dataset}.csv")
        masked = masking_selection(panel, history, special, dataset, start, end)
        if not masked.empty:
            rows.append(masked.assign(Dataset=dataset))
    if not rows:
        st.info("Masking cannot be assigned to individual municipalities. Select a whole district, region or mainland Portugal.")
    else:
        masked = pd.concat(rows, ignore_index=True)
        plot = masked.assign(period=masked["period"].dt.to_timestamp())
        chart(st, px.line(plot, x="period", y="masking_impact_pct", color="Dataset", markers=True, title="Share of geographically masked energy", labels={"period":"Month", "masking_impact_pct":"Masked share (%)"}))
        totals = masked.groupby("Dataset")[["municipal_energy_kwh", "special_energy_kwh", "all_reported_energy_kwh"]].sum(min_count=1).reset_index()
        totals["Masked share (%)"] = 100*totals["special_energy_kwh"]/totals["all_reported_energy_kwh"].where(totals["all_reported_energy_kwh"] > 0)
        st.dataframe(totals, hide_index=True, width="stretch")
        st.caption("District-level special records are included only for complete districts; unallocated national records only for mainland Portugal. Main dashboard KPIs remain municipal-only.")
    with st.expander("Incomplete municipal coverage"):
        table = data.groupby(["municipality_code", "municipality_name"])[list(measures.values())].agg(lambda s: 100*s.notna().mean()).reset_index()
        table = table.rename(columns={v:k for k,v in measures.items()})
        st.dataframe(table.sort_values("Completed processes"), hide_index=True, width="stretch")
    with st.expander("Integration audit — full snapshot (not filtered)"):
        path = RESULTS_DIR / "audit.json"
        if path.exists():
            audit = json.loads(path.read_text(encoding="utf-8"))["join_analysis"]
            rows = [{"Join":label, **audit[key]} for key,label in [("inner_join","Aggregated inner join"),("left_join","Reference left join"),("outer_join","Aggregated outer join")]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            expansion = audit["cartesian_expansion"]["all_datasets"]
            st.json(expansion)
        else:
            st.info("Run the audit stage to generate audit.json.")


def show_explorer(st, px, history, data, start, end, panel):
    datasets = {"Municipal panel":"municipality_month.csv", "UPAC detail":"upac_detailed.csv",
                "Injection detail":"injection_detailed.csv", "Completed processes detail":"new_installations_detailed.csv",
                "Community detail":"communities_detailed.csv", "Consumption detail":"consumption_detailed.csv"}
    name = st.selectbox("Dataset", list(datasets))
    if name == "Municipal panel":
        selected = data.copy()
    else:
        detail = load_processed_table(datasets[name])
        selected = filter_period(detail[detail["municipality_code"].isin(history["municipality_code"].unique())], start, end)
        names = history[["municipality_code", "municipality_name"]].drop_duplicates()
        selected = selected.merge(names, on="municipality_code", how="left", validate="many_to_one")
    query = st.text_input("Search rows", placeholder="Municipality, code, technology, value…")
    filtered = filter_explorer(selected, query)
    default_columns = list(filtered.columns[:min(12, len(filtered.columns))])
    columns = st.multiselect("Columns", list(filtered.columns), default=default_columns, key=f"explorer_{name}")
    metrics(st, [("Rows", display_value(len(filtered)), None, "Rows after geographic, period and search filters."),
                 ("Available columns", display_value(len(filtered.columns)), None, "Columns in the selected dataset."),
                 ("Municipalities", display_value(filtered["municipality_code"].nunique()), None, "Municipalities represented in the filtered rows.")])
    data_tab, dictionary_tab, stats_tab = st.tabs(["Data", "Data dictionary", "Descriptive statistics"])
    with data_tab:
        if not columns:
            st.info("Select at least one column.")
        else:
            view = filtered[columns].copy()
            for col in view.columns:
                if not isinstance(view[col].dtype, pd.PeriodDtype):
                    continue
                view[col] = view[col].astype("string")
            st.dataframe(view, hide_index=True, width="stretch")
            st.download_button("Download filtered CSV", view.to_csv(index=False, na_rep="__MISSING__").encode("utf-8"), file_name="filtered_data.csv", mime="text/csv")
            st.caption("CSV includes the selected rows and columns. Missing values use the project marker __MISSING__; codes are exported as text values, and should be imported as text to preserve leading zeros.")
    with dictionary_tab:
        st.dataframe(data_dictionary(filtered), hide_index=True, width="stretch")
        st.caption("Core variables have explicit definitions. Other fields are documented in docs/preparation.md and docs/indicators.md. Missingness is calculated after filtering.")
    with stats_tab:
        numerical = filtered.select_dtypes(include="number")
        if numerical.empty:
            st.info("No numeric observations for this selection.")
        else:
            st.dataframe(numerical.describe().T, width="stretch")
            st.caption("Row-level descriptive statistics only. Monthly stocks are not summed over time.")


def main():
    import streamlit as st
    import plotly.express as px

    st.set_page_config(page_title="Energy Analytics | FCD", page_icon="☀️", layout="wide")
    # Native Streamlit containers + one shared Plotly style; no external theme files.
    st.markdown("""<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1500px;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
    [data-testid="stMetricLabel"] {font-weight: 500;}
    </style>""", unsafe_allow_html=True)
    panel, geography = st.cache_data(load_dashboard_data)()
    periods = sorted(panel["period"].unique())
    presets = period_presets(periods)
    years = [p for p in presets if p.isdigit()]
    default_preset = years[-1] if years else "All data"
    default = presets[default_preset]
    state = st.session_state
    catalog = search_catalog(geography)

    st.sidebar.title("Energy Analytics")
    st.sidebar.caption("E-REDES · FCD Project 2")
    choice = st.sidebar.selectbox("Global search", [None, *catalog], format_func=lambda x: x or "Search dashboard…")
    if st.sidebar.button("Apply search", disabled=choice is None):
        apply_search(state, catalog, choice)
    page = st.sidebar.radio("Navigation", PAGES, key="page")
    st.sidebar.divider()
    st.sidebar.header("Filters")
    if st.sidebar.button("Reset filters"):
        state.update({"region":None, "district":None, "municipality":None, "time_preset":default_preset, "period_range":default})
    region = st.sidebar.selectbox("Region", [None, *sorted(geography["region"].unique())], format_func=lambda x: x or "All regions", key="region")
    options = filter_geography(geography, region=region)
    districts = options.drop_duplicates("district_code").set_index("district_code")["district_name"].to_dict()
    if state.get("district") not in [None, *districts]:
        state["district"] = None
    district = st.sidebar.selectbox("District", [None, *sorted(districts, key=districts.get)], format_func=lambda x: districts.get(x, "All districts"), key="district")
    options = filter_geography(options, district=district)
    names = options.set_index("municipality_code")["municipality_name"].to_dict()
    if state.get("municipality") not in [None, *names]:
        state["municipality"] = None
    municipality = st.sidebar.selectbox("Municipality", [None, *sorted(names, key=names.get)], format_func=lambda x: f"{names[x]} ({x})" if x is not None else "All municipalities", key="municipality")

    def set_preset():
        if state["time_preset"] in presets:
            state["period_range"] = presets[state["time_preset"]]

    def set_custom():
        state["time_preset"] = "Custom"

    period_options = [str(p) for p in periods]
    saved_range = state.get("period_range")
    if saved_range is not None and (
        not isinstance(saved_range, (tuple, list))
        or len(saved_range) != 2
        or any(p not in period_options for p in saved_range)
        or saved_range[0] > saved_range[1]
    ):
        state["period_range"] = default
        state["time_preset"] = default_preset

    st.sidebar.selectbox(
        "Quick period", [*presets, "Custom"],
        index=list(presets).index(default_preset),
        key="time_preset", on_change=set_preset
    )
    start, end = st.sidebar.select_slider(
        "Period", options=period_options, value=default,
        key="period_range", on_change=set_custom
    )
    st.sidebar.caption(f"Snapshot: {periods[0]} to {periods[-1]}")
    history = filter_geography(panel, region, district, municipality)
    data = filter_period(history, start, end)
    if data.empty:
        st.info("No observations for the selected filters.")
        return
    st.title(page)
    scope = " / ".join([str(v) for v in [region, districts.get(district), names.get(municipality)] if v]) or "Mainland Portugal"
    st.caption(f"{scope}  ·  {start} – {end}  ·  {data['municipality_code'].nunique()} municipalities  ·  Municipal records only")
    pages = {"Overview":show_overview, "UPAC":show_upac, "Injection":show_injection,
             "New Installations":show_new_installations, "Communities":show_communities,
             "Consumption":show_consumption, "Data Quality":show_quality, "Data Explorer":show_explorer}
    pages[page](st, px, history, data, start, end, panel)
    st.divider()
    st.caption("Source: E-REDES Open Data · Processed FCD project snapshot. Clear Streamlit cache after regenerating the data.")


if __name__ == "__main__":
    main()
