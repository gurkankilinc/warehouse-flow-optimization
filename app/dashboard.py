"""Warehouse Flow Optimization — interactive dashboard.

Run with::

    streamlit run app/dashboard.py

Eleven views, one per question the project answers:

  Overview          what problem, what goal, what solution, what to do about it
  Warehouse         the facility in detail, and where the demand actually sits
  Placement         weekly slot assignment (ABC vs forecast x urgency)
  Evacuation        dispatch, batching, routing, and dock loading layers
  Journey           one order's physical trip through the building, animated
  Optimization Map  how every optimization layer maps onto the floor and flow
  Putaway           a pallet arrives — which slot, and why
  What-If & ROI     live fast-slice simulator and annualized financial ROI
  ERP Upload        upload ERP CSVs/ZIP, validate schema, optimize & export
  3D Replay         offline 3D perspective replay driven by the event log
  Results           the measured evidence, including Phases 3–5 and what did not work

Everything is read from artefacts the pipeline produced. The dashboard never
trains a model: if the cache is missing it says which command to run rather than
silently spending two minutes fitting three models on page load.

**Layout rule:** no element may exceed its container width. Figures are built
through ``theme.new_figure`` (which caps width) and rendered with
``use_container_width=True``; side-by-side comparisons use ``st.columns`` rather
than one double-width figure. A single over-wide element gives the page a
horizontal scrollbar, and Streamlit's fixed-position sidebar then paints at both
scroll extremes — the "left side drawn twice" bug this dashboard started with.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG, REPORTS_DIR  # noqa: E402
from src.experiments.pipeline import CONTEXT_CACHE  # noqa: E402
from src.policies.routing import build_distance_matrix, route_nn_2opt, route_s_shape  # noqa: E402
from src.policies.slotting import abc_xyz_classes  # noqa: E402
from src.simulation.generate import load_dataset  # noqa: E402

from app.cold_start import build_lightweight_context
from app.erp_workflow import (
    build_erp_template_zip,
    load_erp_uploads,
    run_erp_optimization_pipeline,
)
from app.i18n import LANGUAGES, t  # noqa: E402
from app.svg_map import render_journey_svg  # noqa: E402
from app.whatif import (  # noqa: E402
    build_dashboard_comparison_replay_html,
    build_dashboard_replay_html,
    compute_roi,
    run_whatif_comparison,
)
from src.reporting.executive import (  # noqa: E402
    build_executive_report_data,
    render_executive_html,
    render_executive_markdown,
)
from app.theme import (  # noqa: E402
    CSS,
    HEAT_CMAP,
    PALETTE,
    apply_matplotlib_style,
    distance_bands,
    draw_floor_plan,
    new_figure,
    rack_cell_demand,
)

st.set_page_config(
    page_title="Warehouse Flow Optimization",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_tables():
    return load_dataset()


@st.cache_resource(show_spinner=False)
def get_context():
    import joblib

    if CONTEXT_CACHE.exists():
        try:
            context = joblib.load(CONTEXT_CACHE)
            if not context.tables:
                context.tables = get_tables()
            return context
        except Exception:  # noqa: BLE001 - fall back to cold-start context
            pass
    try:
        return build_lightweight_context(get_tables())
    except Exception:  # noqa: BLE001 - surface missing artefacts only if fallback fails
        return None


@st.cache_data(show_spinner=False)
def get_report(name: str):
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def get_visits() -> pd.Series:
    """Pick count per SKU over the simulated window."""
    return get_tables()["order_lines"].groupby("sku_id").size()


@st.cache_data(show_spinner=False)
def get_abc_xyz() -> pd.DataFrame:
    """ABC/XYZ classes, cached.

    This groups 1.3 million daily-demand rows. Recomputing it on every rerun
    would make the urgency slider on the placement tab unusable -- the whole
    point of that control is that the layout moves as you drag it.
    """
    tables = get_tables()
    return abc_xyz_classes(tables["daily_demand"], tables["sku_catalog"])


def card(title: str, body_md: str, kind: str = "accent") -> None:
    """A bordered callout whose body is real Markdown.

    An earlier version wrapped the body in a raw ``<div>``, which meant Streamlit
    never ran Markdown over it and ``**bold**`` reached the page as literal
    asterisks. Using a native bordered container keeps the styling and lets the
    body render properly.
    """
    colour = {
        "accent": PALETTE["amber"],
        "negative": PALETTE["red"],
        "positive": PALETTE["green"],
    }.get(kind, PALETTE["amber"])

    with st.container(border=True):
        st.markdown(
            f"<div style='color:{colour};font-weight:700;font-size:0.95rem;"
            f"margin-bottom:0.35rem'>{title}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(body_md)


# ----------------------------------------------------------------------
# Diagrams
# ----------------------------------------------------------------------


def _gain_label(deltas, scenario: str, lang: str, *, distance: bool = False):
    """Headline and caption for one layer, read from the paired-difference table.

    A gain whose 95% interval straddles zero is shown as "~ 0", never as the
    point estimate. Printing "+0.1 pp" for slotting would present a number the
    data cannot tell apart from no effect as if it were a finding.
    """
    tr = lang == "tr"
    if deltas is None:
        return None, None
    if distance:
        row = deltas[(deltas["kpi"] == "distance_per_line_m") & (deltas["scenario"] == scenario)]
        if row.empty:
            return None, None
        return f"{row['relative_pct'].iloc[0]:+.1f}%", ("yürüme mesafesi" if tr else "walking distance")
    row = deltas[(deltas["kpi"] == "on_time_rate") & (deltas["scenario"] == scenario)]
    if row.empty:
        return None, None
    r = row.iloc[0]
    lo, hi, mean = 100 * r.delta_ci95_low, 100 * r.delta_ci95_high, 100 * r.delta_mean
    if lo <= 0.0 <= hi:
        return "≈ 0 pp", ("zamanında sevk · aralık sıfırı kesiyor" if tr
                          else "on-time · interval crosses zero")
    return f"{mean:+.1f} pp", ("zamanında sevk" if tr else "on-time rate")


def draw_layer_diagram(lang: str, deltas):
    """The decision layers of both halves of shipping, with their measured gain."""
    fig, ax = new_figure(8.4, 5.6)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    tr = lang == "tr"
    layers = [
        {
            "y": 7.2,
            "title": "1 · YERLEŞTİRME  ·  haftalık" if tr else "1 · PLACEMENT  ·  weekly",
            "decision": "Hangi ürün hangi rafta?" if tr else "Which SKU in which slot?",
            "input": "Talep tahmini × aciliyet" if tr else "Forecast demand x urgency",
            "method": "Kısıtlı atama" if tr else "Constrained assignment",
            "gain": _gain_label(deltas, "slotting_only", lang),
            "colour": PALETTE["blue"],
        },
        {
            "y": 5.2,
            "title": "2 · TAHLİYE, TOPLAMA  ·  dakikalar" if tr else "2 · EVACUATION, PICKING  ·  minutes",
            "decision": "Sıradaki sipariş hangisi?" if tr else "Which order is picked next?",
            "input": "Teslim süresi, tahmini süre" if tr else "Deadline, predicted pick time",
            "method": "Triage (Moore-Hodgson)",
            "gain": _gain_label(deltas, "dispatch_only", lang),
            "colour": PALETTE["amber"],
        },
        {
            "y": 3.2,
            "title": "2 · TAHLİYE, ROTA  ·  saniyeler" if tr else "2 · EVACUATION, ROUTE  ·  seconds",
            "decision": "Duraklar hangi sırayla?" if tr else "In what sequence are stops visited?",
            "input": "Raf koordinatları" if tr else "Slot coordinates",
            "method": "En yakın komşu + 2-opt" if tr else "Nearest neighbour + 2-opt",
            "gain": _gain_label(deltas, "routing_only", lang, distance=True),
            "colour": PALETTE["green"],
        },
        {
            "y": 1.2,
            "title": "2 · TAHLİYE, YÜKLEME  ·  kapıda" if tr else "2 · EVACUATION, LOADING  ·  at the door",
            "decision": "Araca önce ne yüklenir?" if tr else "What goes on the deck first?",
            "input": "Kurtarılabilir mi, yükleme maliyeti" if tr else "Still savable? Loading cost",
            "method": "Triage" ,
            "gain": _gain_label(deltas, "loading_only", lang),
            "colour": PALETTE["cold"],
        },
    ]

    for layer in layers:
        y = layer["y"]
        ax.add_patch(
            FancyBboxPatch(
                (0.3, y - 0.72),
                9.4,
                1.5,
                boxstyle="round,pad=0.04",
                facecolor=PALETTE["ground"],
                edgecolor=layer["colour"],
                linewidth=1.4,
            )
        )
        ax.text(0.6, y + 0.52, layer["title"], color=layer["colour"], fontsize=9, weight="bold")
        ax.text(0.6, y + 0.06, layer["decision"], color=PALETTE["text"], fontsize=9)
        ax.text(
            0.6, y - 0.42,
            f"← {layer['input']}      ⚙ {layer['method']}",
            color=PALETTE["steel"], fontsize=7.5,
        )
        headline, caption = layer["gain"]
        if headline is not None:
            ax.text(
                9.4, y + 0.05, headline,
                color=layer["colour"], fontsize=13, weight="bold", ha="right",
                family="monospace",
            )
            ax.text(9.4, y - 0.42, caption, color=PALETTE["steel"], fontsize=7, ha="right")

    for upper, lower in ((7.2, 5.2), (5.2, 3.2), (3.2, 1.2)):
        ax.annotate(
            "", xy=(5.0, lower + 0.8), xytext=(5.0, upper - 0.75),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["steel_dim"], lw=1.2),
        )

    ax.text(
        5.0, 8.85,
        "Talep tahmini (ML-1) yerleştirmeyi besler" if tr
        else "The demand forecast (ML-1) feeds placement",
        color=PALETTE["steel"], fontsize=8, ha="center", style="italic",
    )
    return fig


def draw_order_stages(lang: str):
    """The physical stages an order passes through, and where the deadline comes from."""
    fig, ax = new_figure(8.4, 2.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    tr = lang == "tr"
    stages = (
        ["Sipariş\ngelir", "Kuyrukta\nbekler", "Tura\natanır", "Toplanır", "Hazırlanır", "Kamyona\nyüklenir"]
        if tr
        else ["Order\narrives", "Waits in\nqueue", "Assigned\nto a tour", "Picked", "Staged", "Loaded on\ntruck"]
    )
    colours = [PALETTE["steel"]] * 2 + [PALETTE["amber"]] * 3 + [PALETTE["blue"]]

    width = 1.42
    for i, (label, colour) in enumerate(zip(stages, colours)):
        x = 0.25 + i * 1.62
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.15), width, 0.95,
                boxstyle="round,pad=0.03",
                facecolor=PALETTE["ground"], edgecolor=colour, linewidth=1.2,
            )
        )
        ax.text(x + width / 2, 1.62, label, color=PALETTE["text"], fontsize=7.5,
                ha="center", va="center")
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + width + 0.18, 1.62), xytext=(x + width + 0.02, 1.62),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["steel_dim"], lw=1.1))

    ax.annotate(
        "", xy=(9.05, 1.1), xytext=(9.05, 0.55),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.2),
    )
    ax.text(
        9.0, 0.3,
        "son hazırlık anı = kamyon kalkışı − hazırlık tamponu" if tr
        else "staging deadline = truck departure − staging buffer",
        color=PALETTE["red"], fontsize=7.5, ha="right",
    )
    return fig


def draw_timeline(order_row, lang: str):
    """Where this order's deadline sits between its arrival and its truck."""
    fig, ax = new_figure(8.4, 1.9)
    tr = lang == "tr"

    created = float(order_row["created_h"])
    deadline = float(order_row["deadline_h"])
    departure = float(order_row["truck_departure_h"])
    span = max(departure - created, 1e-6)

    ax.set_xlim(-0.06 * span, span * 1.12)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.plot([0, span], [0.55, 0.55], color=PALETTE["steel_dim"], lw=3, solid_capstyle="round")
    ax.plot([0, deadline - created], [0.55, 0.55], color=PALETTE["amber"], lw=3,
            solid_capstyle="round")

    marks = [
        (0.0, "Sipariş gelir" if tr else "Order arrives", PALETTE["green"]),
        (deadline - created, "Son hazırlık anı" if tr else "Staging deadline", PALETTE["red"]),
        (span, "Kamyon kalkar" if tr else "Truck departs", PALETTE["blue"]),
    ]
    for x, label, colour in marks:
        ax.plot([x], [0.55], marker="o", ms=9, color=colour, zorder=3)
        ax.text(x, 0.80, label, color=colour, fontsize=8, ha="center")
        ax.text(x, 0.30, f"+{x:.1f} h", color=PALETTE["steel"], fontsize=7.5,
                ha="center", family="monospace")

    ax.text(
        span * 0.5, 0.05,
        f"{'Toplam süre' if tr else 'Total window'}: {span:.1f} h",
        color=PALETTE["steel"], fontsize=7.5, ha="center",
    )
    return fig


# ----------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------


def view_overview(lang: str, tables, context):
    raw = get_report("scenario_raw.csv")

    st.subheader(t("ov_problem_h", lang))
    st.markdown(t("ov_problem", lang))

    left, right = st.columns(2)
    with left:
        card(t("ov_goal_h", lang), t("ov_goal", lang))
    with right:
        card(t("ov_solution_h", lang), t("ov_solution", lang))

    if raw is not None and "baseline" in set(raw["scenario"]):
        means = raw.groupby("scenario")["on_time_rate"].mean()
        dist = raw.groupby("scenario")["distance_per_line_m"].mean()
        base_miss = 100 * (1 - means["baseline"])
        best = (1 - means).idxmin()
        best_miss = 100 * (1 - means[best])

        st.subheader(t("ov_headline_h", lang))
        cols = st.columns(3)
        cols[0].metric(f"{t('rs_missed', lang)} — {t('rs_baseline', lang)}", f"{base_miss:.2f}%")
        cols[1].metric(
            f"{t('rs_missed', lang)} — {t('rs_best', lang)}",
            f"{best_miss:.2f}%",
            f"{100 * (best_miss / base_miss - 1):.0f}%",
            delta_color="inverse",
        )
        cols[2].metric(
            t("rs_distance", lang),
            f"{dist[best]:.2f} m",
            f"{100 * (dist[best] / dist['baseline'] - 1):.1f}%",
            delta_color="inverse",
        )

    st.divider()
    st.subheader(t("ov_reco_h", lang))
    st.markdown(t("ov_reco", lang))

    st.divider()
    card(t("ov_honest_h", lang), t("ov_honest", lang), kind="negative")


def view_warehouse(lang: str, tables, context):
    cfg = CONFIG.warehouse
    slots = tables["warehouse_slots"]
    catalog = tables["sku_catalog"]
    tr = lang == "tr"

    # ---------------- specification ----------------
    st.subheader(t("wh_specs_h", lang))
    spec_rows = [
        ("Koridor sayısı" if tr else "Picking aisles", f"{cfg.n_aisles}"),
        ("Koridor başına göz" if tr else "Bays per aisle", f"{cfg.bays_per_aisle}"),
        ("Raf yüzü (koridor başına)" if tr else "Rack faces per aisle", f"{cfg.sides}"),
        ("Kat sayısı" if tr else "Levels", f"{cfg.levels}"),
        ("Toplam raf gözü" if tr else "Total storage slots", f"{cfg.n_slots:,}"),
        ("Ürün çeşidi (SKU)" if tr else "Distinct SKUs", f"{len(catalog):,}"),
        ("Doluluk" if tr else "Slot occupancy", f"{100 * len(catalog) / cfg.n_slots:.0f}%"),
        ("Koridor genişliği" if tr else "Aisle width", f"{cfg.aisle_width:.1f} m"),
        ("Göz derinliği" if tr else "Bay depth", f"{cfg.bay_depth:.1f} m"),
        ("Koridor uzunluğu" if tr else "Aisle length", f"{cfg.aisle_length:.1f} m"),
        ("Bina genişliği" if tr else "Building width",
         f"{(cfg.n_aisles - 1) * cfg.aisle_width:.1f} m"),
        ("Çapraz koridorlar" if tr else "Cross aisles",
         ", ".join(f"y={v:.1f} m" for v in cfg.cross_aisle_ys)),
        ("Dock'a en kısa / en uzun" if tr else "Nearest / farthest slot",
         f"{slots.dock_distance.min():.1f} / {slots.dock_distance.max():.1f} m"),
    ]
    ops_rows = [
        ("Toplayıcı" if tr else "Pickers", f"{CONFIG.picking.n_pickers}"),
        ("Mal kabul personeli" if tr else "Putaway crew", f"{CONFIG.picking.n_putaway_workers}"),
        ("Vardiya" if tr else "Shift",
         f"{CONFIG.simulation.shift_start_hour:.0f}:00 – {CONFIG.simulation.shift_end_hour:.0f}:00"),
        ("Yürüme hızı" if tr else "Walking speed", f"{CONFIG.picking.walking_speed_mps:.2f} m/s"),
        ("Araba kapasitesi" if tr else "Cart capacity",
         f"{CONFIG.picking.max_lines_per_tour} {'kalem' if tr else 'lines'} / "
         f"{CONFIG.picking.max_volume_per_tour_l:.0f} L"),
        ("Günlük kamyon kalkışı" if tr else "Truck departures per day",
         ", ".join(f"{h:.0f}:00" for h in CONFIG.truck.departure_hours)),
        ("Dock kapısı" if tr else "Dock doors", f"{CONFIG.truck.n_docks}"),
        ("Hazırlık tamponu" if tr else "Staging buffer", f"{CONFIG.truck.staging_buffer_h:.1f} h"),
        ("Kamyon kapasitesi" if tr else "Truck capacity",
         f"{CONFIG.truck.truck_capacity_orders} {'sipariş' if tr else 'orders'}"),
        ("Servis seviyeleri" if tr else "Service levels",
         ", ".join(CONFIG.demand.service_levels)),
    ]
    left, right = st.columns(2)
    left.dataframe(
        pd.DataFrame(spec_rows, columns=["", "Değer" if tr else "Value"]),
        use_container_width=True, hide_index=True,
    )
    right.dataframe(
        pd.DataFrame(ops_rows, columns=["", "Değer" if tr else "Value"]),
        use_container_width=True, hide_index=True,
    )

    # ---------------- zones ----------------
    st.subheader(t("wh_zones_h", lang))
    n_cold_slots = int(slots.is_cold.sum())
    n_ground = int(slots.is_ground.sum())
    n_cold_sku = int(catalog.is_cold.sum())
    n_heavy_sku = int(catalog.is_heavy.sum())
    zone_rows = [
        (
            "Soğuk zincir" if tr else "Cold chain",
            f"{'Koridor' if tr else 'Aisles'} {min(cfg.cold_zone_aisles)}–{max(cfg.cold_zone_aisles)}",
            f"{n_cold_slots:,} {'göz' if tr else 'slots'}",
            f"{n_cold_sku:,} SKU",
            ("Soğuk ürünler yalnızca burada; ortam ürünleri buraya giremez"
             if tr else "Cold SKUs must be here; ambient SKUs may not"),
        ),
        (
            "Ağır ürün" if tr else "Heavy goods",
            "Zemin kat" if tr else "Ground level only",
            f"{n_ground:,} {'göz' if tr else 'slots'}",
            f"{n_heavy_sku:,} SKU",
            ("Ergonomi: ağır ürün üst katlara çıkmaz"
             if tr else "Ergonomics: heavy SKUs never go above floor level"),
        ),
    ]
    st.dataframe(
        pd.DataFrame(
            zone_rows,
            columns=(
                ["Bölge", "Konum", "Kapasite", "Bağlayan SKU", "Kısıt"] if tr
                else ["Zone", "Location", "Capacity", "SKUs bound", "Constraint"]
            ),
        ),
        use_container_width=True, hide_index=True,
    )

    if context is None:
        st.warning(t("artifacts_missing", lang))
        return

    # ---------------- heat map ----------------
    st.divider()
    st.subheader(t("wh_heat_h", lang))
    st.caption(t("wh_heat_help", lang))

    visits = get_visits()
    base_cells = rack_cell_demand(slots, context.abc_assignment, visits)
    opt_cells = rack_cell_demand(slots, context.urgency_assignment, visits)

    left, right = st.columns(2)
    for column, (cells, title) in zip(
        (left, right),
        [
            (base_cells, "Taban: geçmişe dayalı ABC" if tr else "Baseline: trailing ABC"),
            (opt_cells, "Optimize: tahmin × aciliyet" if tr else "Optimised: forecast x urgency"),
        ],
    ):
        with column:
            fig, ax = new_figure(5.2, 4.4)
            mappable = draw_floor_plan(ax, cfg, cell_values=cells, cmap=HEAT_CMAP, vmin=0, vmax=100)
            ax.set_title(title, fontsize=9)
            if mappable is not None:
                bar = fig.colorbar(mappable, ax=ax, shrink=0.72, pad=0.02)
                bar.set_label("yüzdelik dilim" if tr else "percentile", fontsize=7.5)
                bar.ax.tick_params(labelsize=7)
            st.pyplot(fig, use_container_width=True)

    # ---------------- distance bands ----------------
    st.subheader(t("wh_bands_h", lang))
    st.caption(t("wh_bands_help", lang))

    base_bands = distance_bands(slots, context.abc_assignment, visits)
    opt_bands = distance_bands(slots, context.urgency_assignment, visits)

    fig, ax = new_figure(8.4, 3.4)
    idx = np.arange(len(base_bands))
    ax.bar(idx - 0.2, base_bands["share_pct"], 0.4,
           label="Taban" if tr else "Baseline", color=PALETTE["steel"])
    ax.bar(idx + 0.2, opt_bands["share_pct"], 0.4,
           label="Optimize" if tr else "Optimised", color=PALETTE["amber"])
    ax.set_xticks(idx)
    ax.set_xticklabels(base_bands["band"], fontsize=7.5)
    ax.set_xlabel("dock'tan mesafe (m)" if tr else "distance from dock (m)")
    ax.set_ylabel("toplama işi payı (%)" if tr else "share of picking work (%)")
    ax.legend(fontsize=8)
    st.pyplot(fig, use_container_width=True)

    near = base_bands["share_pct"].iloc[:2].sum(), opt_bands["share_pct"].iloc[:2].sum()
    st.caption(
        (f"İlk 20 m içindeki toplama işi payı — taban %{near[0]:.1f}, optimize %{near[1]:.1f}."
         if tr else
         f"Share of picking work within the first 20 m — baseline {near[0]:.1f}%, "
         f"optimised {near[1]:.1f}%.")
    )

    # ---------------- ABC x XYZ ----------------
    st.divider()
    st.subheader(t("wh_abcxyz_h", lang))
    st.caption(t("wh_abcxyz_help", lang))
    classes = get_abc_xyz()
    matrix = classes.groupby(["abc_class", "xyz_class"]).size().unstack(fill_value=0)
    share = (
        classes.groupby("abc_class")["total_demand"].sum() / classes["total_demand"].sum() * 100
    ).round(1)
    left, right = st.columns([2, 1])
    left.dataframe(matrix, use_container_width=True)
    right.dataframe(
        share.rename("% " + ("talep payı" if tr else "of demand")).to_frame(),
        use_container_width=True,
    )


def view_optimization_map(lang: str, tables, context):
    st.subheader(t("map_h", lang))
    st.markdown(t("map_intro", lang))

    deltas = get_report("scenario_deltas.csv")
    st.pyplot(draw_layer_diagram(lang, deltas), use_container_width=True)

    st.subheader(t("map_flow_h", lang))
    st.pyplot(draw_order_stages(lang), use_container_width=True)

    st.subheader(t("map_table_h", lang))
    tr = lang == "tr"

    def gain_text(key: str, *, distance: bool = False) -> str:
        parts = []
        on_time, caption = _gain_label(deltas, key, lang)
        if on_time is not None:
            parts.append(f"{on_time} {'zamanında' if tr else 'on-time'}"
                         + (" (aralık sıfırı kesiyor)" if tr and on_time.startswith("≈")
                            else " (interval crosses zero)" if on_time.startswith("≈") else ""))
        if distance:
            dist, _ = _gain_label(deltas, key, lang, distance=True)
            if dist is not None:
                parts.append(f"{dist} {'mesafe' if tr else 'distance'}")
        return " · ".join(parts) if parts else "—"

    rows = [
        (
            "Yerleştirme" if tr else "Placement",
            "Haftalık" if tr else "Weekly",
            "Ürün → raf gözü" if tr else "SKU to slot",
            "ABC (geçmiş talep)" if tr else "ABC on trailing demand",
            "Tahmin × aciliyet, kısıtlı atama" if tr else "Forecast x urgency, constrained assignment",
            gain_text("slotting_only", distance=True),
        ),
        (
            "Tahliye · toplama" if tr else "Evacuation · picking",
            "Dakikalar" if tr else "Minutes",
            "Sıradaki sipariş + gruplama" if tr else "Next order + batching",
            "EDD (en erken teslim)" if tr else "EDD (earliest due date)",
            "Triage (Moore-Hodgson)",
            gain_text("dispatch_only", distance=True),
        ),
        (
            "Tahliye · rota" if tr else "Evacuation · route",
            "Saniyeler" if tr else "Seconds",
            "Durak sırası" if tr else "Stop sequence",
            "S-shape",
            "En yakın komşu + 2-opt" if tr else "Nearest neighbour + 2-opt",
            gain_text("routing_only", distance=True),
        ),
        (
            "Tahliye · yükleme" if tr else "Evacuation · loading",
            "Kapıda" if tr else "At the door",
            "Araca ne yüklenir" if tr else "What goes on the deck",
            "FIFO (hazırlama sırası)" if tr else "FIFO (staging order)",
            "Triage",
            gain_text("loading_only"),
        ),
    ]
    st.dataframe(
        pd.DataFrame(
            rows,
            columns=[
                t("map_col_layer", lang), t("map_col_horizon", lang),
                t("map_col_decision", lang), t("map_col_baseline", lang),
                t("map_col_optimized", lang), t("map_col_gain", lang),
            ],
        ),
        use_container_width=True, hide_index=True,
    )


def view_placement(lang: str, tables, context):
    """Half one of shipping: what goes near the ramp, and on what basis."""
    tr = lang == "tr"
    st.subheader(t("two_halves_h", lang))
    st.markdown(t("two_halves", lang))
    st.divider()

    st.subheader(t("pl_h", lang))
    st.markdown(t("pl_intro", lang))

    if context is None:
        st.warning(t("artifacts_missing", lang))
        return

    catalog = tables["sku_catalog"]
    slots = tables["warehouse_slots"].set_index("slot_id")

    # ---- the score, recomputed live so beta can be explored -----------
    st.markdown(f"#### {t('pl_beta_h', lang)}")
    st.caption(t("pl_beta_help", lang))
    beta = st.slider(
        "β — " + ("aciliyet ağırlığı" if tr else "urgency weight"),
        0.0, 6.0, float(CONFIG.policy.urgency_beta), 0.5,
    )

    visits = context.forecast_visits.reindex(catalog["sku_id"], fill_value=0.0)
    share = context.urgency_share.reindex(catalog["sku_id"], fill_value=0.0)
    scored = pd.DataFrame(
        {
            "sku_id": catalog["sku_id"].to_numpy(),
            "category": catalog["category"].to_numpy(),
            "forecast_picks": visits.to_numpy(),
            "same_day_share": share.to_numpy(),
        }
    )
    scored["urgency_weight"] = 1.0 + beta * scored["same_day_share"]
    scored["score"] = scored["forecast_picks"] * scored["urgency_weight"]
    scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
    scored["rank"] = np.arange(1, len(scored) + 1)

    assigned = context.urgency_assignment.set_index("sku_id")["slot_id"]
    scored["distance_m"] = (
        scored["sku_id"].map(assigned).map(slots["dock_distance"]).to_numpy()
    )

    # ---- explain one product -------------------------------------------
    st.markdown(f"#### {t('pl_why_h', lang)}")
    sku_id = st.selectbox("SKU", scored["sku_id"].tolist(), key="placement_sku")
    row = scored[scored["sku_id"] == sku_id].iloc[0]

    cols = st.columns(5)
    cols[0].metric(t("pl_forecast_picks", lang), f"{row['forecast_picks']:.0f}")
    cols[1].metric(t("pa_urgency", lang), f"{100 * row['same_day_share']:.0f}%")
    cols[2].metric(t("pl_urgency_w", lang), f"×{row['urgency_weight']:.2f}")
    cols[3].metric(t("pl_score", lang), f"{row['score']:.0f}")
    cols[4].metric(t("pl_rank", lang), f"{int(row['rank'])} / {len(scored)}")

    st.caption(
        (f"{row['forecast_picks']:.0f} toplama × {row['urgency_weight']:.2f} aciliyet "
         f"= {row['score']:.0f} skor → {len(scored)} ürün içinde "
         f"{int(row['rank'])}. sırada → dock'a {row['distance_m']:.1f} m"
         if tr else
         f"{row['forecast_picks']:.0f} picks x {row['urgency_weight']:.2f} urgency "
         f"= {row['score']:.0f} score -> ranked {int(row['rank'])} of {len(scored)} "
         f"-> {row['distance_m']:.1f} m from the dock")
    )

    # ---- who is near, who is far ---------------------------------------
    show = ["sku_id", "category", "forecast_picks", "same_day_share",
            "urgency_weight", "score", "distance_m"]
    headers = (
        ["SKU", "Kategori", "Tahmini toplama", "Aynı-gün payı", "Aciliyet", "Skor", "Mesafe (m)"]
        if tr else
        ["SKU", "Category", "Forecast picks", "Same-day share", "Urgency", "Score", "Distance (m)"]
    )
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{t('pl_near_h', lang)}**")
        near = scored.nsmallest(15, "distance_m")[show]
        near.columns = headers
        st.dataframe(near.round(2), use_container_width=True, hide_index=True)
    with right:
        st.markdown(f"**{t('pl_far_h', lang)}**")
        far = scored.nlargest(15, "distance_m")[show]
        far.columns = headers
        st.dataframe(far.round(2), use_container_width=True, hide_index=True)

    # ---- profile by distance --------------------------------------------
    st.markdown(f"#### {t('pl_profile_h', lang)}")
    st.caption(t("pl_profile_help", lang))

    classes = get_abc_xyz().set_index("sku_id")
    scored["abc_class"] = scored["sku_id"].map(classes["abc_class"])
    band = 10.0
    scored["band"] = (scored["distance_m"] // band * band).astype(float)

    profile = (
        scored.dropna(subset=["band"])
        .groupby(["band", "abc_class"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    fig, ax = new_figure(8.0, 3.4)
    bottom = np.zeros(len(profile))
    colours = {"A": PALETTE["amber"], "B": PALETTE["steel"], "C": PALETTE["steel_dim"]}
    for cls in [c for c in ("A", "B", "C") if c in profile.columns]:
        ax.bar(profile.index, profile[cls], width=band * 0.85, bottom=bottom,
               label=f"{cls}", color=colours[cls])
        bottom += profile[cls].to_numpy()
    ax.set_xlabel("dock'a mesafe (m)" if tr else "distance from dock (m)")
    ax.set_ylabel("ürün sayısı" if tr else "products")
    ax.legend(fontsize=8)
    st.pyplot(fig, use_container_width=True)


def view_evacuation(lang: str, tables, context):
    """Half two of shipping: finding the stock and getting it onto the vehicle."""
    tr = lang == "tr"
    st.subheader(t("ev_h", lang))
    st.markdown(t("ev_intro", lang))

    raw = get_report("scenario_raw.csv")
    if raw is None:
        st.warning(t("no_results_yet", lang))
        return

    means = raw.groupby("scenario", sort=False).mean(numeric_only=True)

    # ---- miss attribution -----------------------------------------------
    st.markdown(f"#### {t('ev_attrib_h', lang)}")
    if "miss_share__picking" in means.columns:
        fig, ax = new_figure(8.0, 2.8)
        order = [s for s in ("baseline", "optimized") if s in means.index]
        y = np.arange(len(order))
        pick = means.loc[order, "miss_share__picking"] * 100
        load = means.loc[order, "miss_share__loading"] * 100
        ax.barh(y, pick, color=PALETTE["amber"], label=t("ev_miss_picking", lang))
        ax.barh(y, load, left=pick, color=PALETTE["blue"], label=t("ev_miss_loading", lang))
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_xlabel("kaçırılan siparişlerin dağılımı (%)" if tr
                      else "share of missed orders (%)")
        ax.set_xlim(0, 100)
        ax.legend(fontsize=8, loc="lower right")
        st.pyplot(fig, use_container_width=True)

        base = means.loc["baseline"]
        card(
            t("ev_ceiling_h", lang),
            (f"Tabanda kaçırılan siparişlerin **%{100 * base['miss_share__loading']:.0f}"
             f"**'ı yükleme kaynaklı. Toplama, gruplama ve rota optimizasyonu bu kısma "
             f"dokunamaz — ne kadar iyi toplarsanız toplayın, mal hazır olduğu hâlde "
             f"ekip yetişemiyorsa kamyon onsuz kalkar. Kalan **%"
             f"{100 * base['miss_share__picking']:.0f}**'lık bölüm ise optimizasyonun "
             f"gerçekten çalışabileceği alandır."
             if tr else
             f"**{100 * base['miss_share__loading']:.0f}%** of the baseline's missed "
             f"orders are caused by loading. Picking, batching and routing cannot touch "
             f"that share — however well you pick, if the stock is ready and the crew "
             f"cannot get to it, the truck leaves without it. The remaining "
             f"**{100 * base['miss_share__picking']:.0f}%** is where optimisation can "
             f"actually work."),
            kind="negative",
        )

    # ---- headline loading metrics ---------------------------------------
    cols = st.columns(4)
    if "mean_staging_dwell_h" in means.columns:
        cols[0].metric(t("ev_staging_dwell", lang),
                       f"{means.loc['baseline', 'mean_staging_dwell_h']:.1f} h")
    if "loading_window_used_pct" in means.columns:
        cols[1].metric(t("ev_window_used", lang),
                       f"{means.loc['baseline', 'loading_window_used_pct']:.0f}%")
    if "mean_orders_per_truck" in means.columns:
        cols[2].metric(t("ev_orders_per_truck", lang),
                       f"{means.loc['baseline', 'mean_orders_per_truck']:.0f}")
    cols[3].metric(
        "Dalga penceresi" if tr else "Release window",
        f"{CONFIG.policy.release_horizon_h:.0f} h",
    )

    # ---- pipeline --------------------------------------------------------
    st.markdown(f"#### {t('ev_pipeline_h', lang)}")
    st.pyplot(draw_order_stages(lang), use_container_width=True)

    st.markdown(f"#### {t('ev_release_h', lang)}")
    st.caption(t("ev_release_help", lang))

    # ---- comparison table ------------------------------------------------
    loading_cols = [
        c for c in (
            "on_time_rate", "miss_share__picking", "miss_share__loading",
            "mean_staging_dwell_h", "p95_staging_dwell_h",
            "loading_window_used_pct", "mean_orders_per_truck",
            "rolled_picking", "rolled_loading",
        )
        if c in means.columns
    ]
    st.markdown(f"#### {t('ev_truck_h', lang)}")
    st.caption(t("ev_truck_help", lang))
    st.dataframe(means[loading_cols].round(3), use_container_width=True)


def view_journey(lang: str, tables, context):
    st.subheader(t("jr_h", lang))
    st.markdown(t("jr_intro", lang))

    if context is None:
        st.warning(t("artifacts_missing", lang))
        return

    tr = lang == "tr"
    cfg = CONFIG.warehouse
    orders = tables["orders"]
    lines = tables["order_lines"]
    slots = tables["warehouse_slots"].set_index("slot_id")

    sizes = lines.groupby("order_id").size()
    candidates = sizes[(sizes >= 6) & (sizes <= 18)].index.tolist()
    if not candidates:
        st.info(t("jr_no_orders", lang))
        return

    order_id = st.selectbox(t("jr_select_order", lang), candidates[:300])
    header = orders[orders["order_id"] == order_id].iloc[0]
    picks = lines[lines["order_id"] == order_id].reset_index(drop=True)

    assignment = context.urgency_assignment.set_index("sku_id")["slot_id"]
    picks["slot_id"] = picks["sku_id"].map(assignment)
    picks = picks.dropna(subset=["slot_id"]).reset_index(drop=True)
    stops = slots.loc[picks["slot_id"]].reset_index()
    stops["sku_id"] = picks["sku_id"].to_numpy()
    stops["units"] = picks["units"].to_numpy()

    xs, ys = stops["x"].to_numpy(), stops["y"].to_numpy()
    cross = cfg.cross_aisle_ys
    s_order, s_len = route_s_shape(xs, ys, cfg.dock_x, cross)
    n_order, n_len = route_nn_2opt(xs, ys, cfg.dock_x, cross)

    cols = st.columns(4)
    cols[0].metric(t("jr_service", lang), header["service_level"])
    cols[1].metric(t("jr_lines", lang), int(len(stops)))
    cols[2].metric("S-shape", f"{s_len:.0f} m")
    cols[3].metric(
        "NN + 2-opt", f"{n_len:.0f} m",
        f"{100 * (n_len / s_len - 1):+.1f}%", delta_color="inverse",
    )

    # ---------------- animation ----------------
    st.markdown(f"#### {t('jr_route_h', lang)}")
    st.caption(t("jr_route_help", lang))

    # A slider needs a range; a one-stop tour has none.
    n_stops = int(len(n_order))
    if n_stops > 1:
        step = st.slider("Durak" if tr else "Stop", 1, n_stops, 1)
    else:
        step = 1

    html = render_journey_svg(
        stops, n_order,
        highlight=step,
        cfg=cfg,
        labels={
            "dock": "DOCK",
            "cold": "SOĞUK BÖLGE" if tr else "COLD ZONE",
            "play": "Oynat" if tr else "Play",
            "pause": "Duraklat" if tr else "Pause",
            "speed": "Hız" if tr else "Speed",
        },
    )
    components.html(html, height=660, scrolling=False)

    # ---------------- per-stop detail ----------------
    dist = build_distance_matrix(xs, ys, cfg.dock_x, cross)
    cumulative, previous = [], 0
    running = 0.0
    for rank, idx in enumerate(n_order):
        running += dist[previous, idx + 1]
        cumulative.append(running)
        previous = idx + 1

    picking = CONFIG.picking
    detail = pd.DataFrame(
        {
            ("Sıra" if tr else "Stop"): np.arange(1, len(n_order) + 1),
            "SKU": stops["sku_id"].to_numpy()[n_order],
            ("Raf gözü" if tr else "Slot"): stops["slot_id"].to_numpy()[n_order],
            ("Koridor" if tr else "Aisle"): stops["aisle"].to_numpy()[n_order],
            ("Kat" if tr else "Level"): stops["level"].to_numpy()[n_order],
            ("Adet" if tr else "Units"): stops["units"].to_numpy()[n_order].astype(int),
            ("Kümülatif mesafe (m)" if tr else "Cumulative distance (m)"):
                np.round(cumulative, 1),
        }
    )
    detail[("Kümülatif süre (dk)" if tr else "Cumulative time (min)")] = np.round(
        (
            np.asarray(cumulative) / picking.walking_speed_mps
            + picking.per_line_time_s * np.arange(1, len(n_order) + 1)
            + picking.per_unit_time_s
            * np.cumsum(stops["units"].to_numpy()[n_order])
            + picking.level_penalty_s
            * np.cumsum(stops["level"].to_numpy()[n_order])
            + picking.setup_time_s
        )
        / 60.0,
        1,
    )

    st.markdown(f"#### {t('jr_stops_h', lang)}")
    st.dataframe(
        detail.style.apply(
            lambda row: [
                f"background-color: {PALETTE['amber_dim']}" if row.name == step - 1 else ""
                for _ in row
            ],
            axis=1,
        ),
        use_container_width=True, hide_index=True,
    )

    # ---------------- timeline ----------------
    st.markdown(f"#### {t('jr_timeline_h', lang)}")
    st.caption(t("jr_timeline_help", lang))
    st.pyplot(draw_timeline(header, lang), use_container_width=True)


def view_putaway(lang: str, tables, context):
    st.subheader(t("pa_h", lang))
    st.markdown(t("pa_intro", lang))

    if context is None:
        st.warning(t("artifacts_missing", lang))
        return

    tr = lang == "tr"
    catalog = tables["sku_catalog"]
    slots = tables["warehouse_slots"]

    sku_id = st.selectbox(t("pa_sku", lang), catalog["sku_id"].tolist())
    sku = catalog[catalog["sku_id"] == sku_id].iloc[0]

    constraints = []
    if bool(sku["is_cold"]):
        constraints.append(t("pa_cold", lang))
    if bool(sku["is_heavy"]):
        constraints.append(t("pa_heavy", lang))

    cols = st.columns(4)
    cols[0].metric(t("pa_category", lang), sku["category"])
    cols[1].metric(t("pa_forecast", lang), f"{context.forecast_visits.get(sku_id, 0):.0f}")
    cols[2].metric(t("pa_urgency", lang), f"{100 * context.urgency_share.get(sku_id, 0.0):.0f}%")
    cols[3].metric(t("pa_constraints", lang), ", ".join(constraints) or t("pa_none", lang))

    recommended = context.urgency_assignment[context.urgency_assignment["sku_id"] == sku_id]
    baseline = context.abc_assignment[context.abc_assignment["sku_id"] == sku_id]
    if recommended.empty or baseline.empty:
        st.info(t("jr_no_orders", lang))
        return

    rec = slots[slots["slot_id"] == recommended["slot_id"].iloc[0]].iloc[0]
    base = slots[slots["slot_id"] == baseline["slot_id"].iloc[0]].iloc[0]
    delta = rec["dock_distance"] - base["dock_distance"]

    left, right = st.columns([1, 1])
    with left:
        st.markdown(
            f"**{t('pa_recommended', lang)}** `{rec['slot_id']}`  \n"
            f"{'koridor' if tr else 'aisle'} {rec['aisle']}, "
            f"{'göz' if tr else 'bay'} {rec['bay']}, "
            f"{'kat' if tr else 'level'} {rec['level']}  \n"
            f"{t('pa_walk', lang)}: **{rec['dock_distance']:.1f} m**"
        )
        st.markdown(
            f"**{t('pa_baseline_slot', lang)}** `{base['slot_id']}` "
            f"({base['dock_distance']:.1f} m) — {t('pa_diff', lang)}: **{delta:+.1f} m**"
        )
    with right:
        fig, ax = new_figure(5.4, 4.4)
        draw_floor_plan(ax, CONFIG.warehouse, show_labels=False)
        ax.scatter([base["x"]], [base["y"]], s=190, marker="s", facecolors="none",
                   edgecolors=PALETTE["steel"], linewidths=2,
                   label="Taban" if tr else "Baseline", zorder=6)
        ax.scatter([rec["x"]], [rec["y"]], s=190, marker="s", facecolors="none",
                   edgecolors=PALETTE["red"], linewidths=2.5,
                   label="Önerilen" if tr else "Recommended", zorder=6)
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.2)
        st.pyplot(fig, use_container_width=True)


def view_results(lang: str, tables, context):
    st.subheader(t("rs_h", lang))
    tr = lang == "tr"

    raw = get_report("scenario_raw.csv")
    deltas = get_report("scenario_deltas.csv")

    if raw is None:
        st.warning(t("no_results_yet", lang))
        return

    headline = [
        "on_time_rate", "distance_per_line_m", "mean_tardiness_h",
        "p95_tardiness_h", "mean_orders_per_tour", "picker_utilisation",
    ]
    available = [c for c in headline if c in raw.columns]
    summary = raw.groupby("scenario", sort=False)[available].mean()
    summary.insert(0, "missed_pct", 100 * (1 - summary["on_time_rate"]))

    best = summary["missed_pct"].idxmin()
    base_missed = summary.loc["baseline", "missed_pct"]

    cols = st.columns(3)
    cols[0].metric(f"{t('rs_missed', lang)} — {t('rs_baseline', lang)}", f"{base_missed:.2f}%")
    cols[1].metric(
        f"{t('rs_best', lang)} ({best})", f"{summary.loc[best, 'missed_pct']:.2f}%",
        f"{100 * (summary.loc[best, 'missed_pct'] / base_missed - 1):.0f}%",
        delta_color="inverse",
    )
    cols[2].metric(
        t("rs_distance", lang), f"{summary.loc[best, 'distance_per_line_m']:.2f} m",
        f"{100 * (summary.loc[best, 'distance_per_line_m'] / summary.loc['baseline', 'distance_per_line_m'] - 1):.1f}%",
        delta_color="inverse",
    )

    st.markdown(f"#### {t('rs_table_h', lang)}")
    st.caption(t("rs_table_help", lang))
    st.dataframe(summary.round(4), use_container_width=True)

    if deltas is not None:
        st.markdown(f"#### {t('rs_delta_h', lang)}")
        st.caption(t("rs_delta_help", lang))
        for kpi in ("on_time_rate", "distance_per_line_m"):
            sub = deltas[deltas["kpi"] == kpi]
            if sub.empty:
                continue
            fig, ax = new_figure(8.0, 2.9)
            colours = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in sub["delta_mean"]]
            if kpi.startswith("distance"):
                colours = [PALETTE["green"] if v < 0 else PALETTE["red"] for v in sub["delta_mean"]]
            ax.barh(
                sub["scenario"], sub["delta_mean"],
                xerr=[sub["delta_mean"] - sub["delta_ci95_low"],
                      sub["delta_ci95_high"] - sub["delta_mean"]],
                color=colours, capsize=4,
            )
            ax.axvline(0, color=PALETTE["steel"], lw=1)
            ax.set_xlabel(f"Δ {kpi} (95% CI)")
            st.pyplot(fig, use_container_width=True)

    # ---------------- capacity ----------------
    curve = get_report("load_curve_raw.csv")
    if curve is not None:
        st.divider()
        st.markdown(f"#### {t('rs_capacity_h', lang)}")
        st.caption(t("rs_capacity_help", lang))
        pivot = curve.pivot_table(index="orders_per_day", columns="scenario",
                                  values="on_time_rate")
        caps = {}
        for scenario in ("baseline", "optimized"):
            ok = pivot.index[pivot[scenario] >= 0.95]
            caps[scenario] = ok.max() if len(ok) else None

        fig, ax = new_figure(8.0, 3.6)
        ax.plot(pivot.index, pivot["baseline"], "o--", lw=2, ms=7,
                color=PALETTE["steel"], label="Taban" if tr else "Baseline")
        ax.plot(pivot.index, pivot["optimized"], "s-", lw=2, ms=7,
                color=PALETTE["amber"], label="Optimize" if tr else "Optimised")
        ax.axhline(0.95, color=PALETTE["red"], ls=":", lw=1.4)
        ax.set_xlabel(t("orders_per_day", lang))
        ax.set_ylabel(t("on_time_rate", lang))
        ax.legend(fontsize=8)
        if all(caps.values()):
            ax.annotate("", xy=(caps["optimized"], 0.95), xytext=(caps["baseline"], 0.95),
                        arrowprops=dict(arrowstyle="<->", color=PALETTE["red"], lw=2))
            ax.annotate(
                f"+{100 * (caps['optimized'] / caps['baseline'] - 1):.0f}% "
                + ("kapasite" if tr else "throughput"),
                ((caps["baseline"] + caps["optimized"]) / 2, 0.88),
                ha="center", color=PALETTE["red"], fontsize=11, weight="bold",
            )
        st.pyplot(fig, use_container_width=True)

    # ---------------- models ----------------
    st.divider()
    st.markdown(f"#### {t('rs_models_h', lang)}")
    st.caption(t("rs_models_help", lang))
    for title, name in (
        ("ML-1 " + ("talep tahmini" if tr else "demand forecast"), "model_demand_backtest.csv"),
        ("ML-2 " + ("toplama süresi" if tr else "pick time"), "model_pick_time.csv"),
        ("ML-3 " + ("SLA riski" if tr else "SLA risk"), "model_sla_risk.csv"),
    ):
        report = get_report(name)
        if report is not None:
            st.markdown(f"*{title}*")
            st.dataframe(report.round(4), use_container_width=True, hide_index=True)

    dispatch = get_report("dispatch_study.csv")
    if dispatch is not None:
        st.markdown(f"*{'Sevkiyat kuralı karşılaştırması' if tr else 'Dispatch rule study'}*")
        st.dataframe(dispatch.round(4), use_container_width=True)

    stress = get_report("stress_summary.csv")
    if stress is not None:
        st.divider()
        st.markdown(f"#### {t('rs_stress_h', lang)}")
        st.caption(t("rs_stress_help", lang))
        st.dataframe(stress.round(4), use_container_width=True, hide_index=True)

    # ---------------- phase 3 deep-dive studies ----------------
    phase3_tables = [
        ("Yükleme darboğazı ve çapraz eğitim" if tr else "Loading crew sweep & cross-training", "loading_study.csv"),
        ("Çok-haftalık donmuş tahmin backtesti" if tr else "Frozen multi-week slotting horizon backtest", "slotting_horizon_backtest.csv"),
        ("Affinity (birlikte alım) yerleştirme" if tr else "Affinity (co-occurrence) slotting study", "slotting_study.csv"),
        ("ML-3 çevrimdışı kalibrasyon & politika-içi" if tr else "ML-3 offline calibration & on-policy", "ml3_study_offline.csv"),
        ("ML-3 uçtan uca triage karşılaştırması" if tr else "ML-3 end-to-end vs plain triage", "ml3_study_e2e.csv"),
    ]
    available_p3 = [(title, get_report(fname)) for title, fname in phase3_tables]
    if any(df is not None for _, df in available_p3):
        st.divider()
        st.markdown(f"#### {t('rs_phase3_h', lang)}")
        st.caption(t("rs_phase3_help", lang))
        for title, df in available_p3:
            if df is not None:
                st.markdown(f"*{title}*")
                st.dataframe(df.round(4), use_container_width=True, hide_index=True)

    # ---------------- phase 5 operational realism studies ----------------
    phase5_tables = [
        ("Rotalama kıyaslaması (Or-opt & tıkanıklık)" if tr else "Routing benchmark (Or-opt & congestion-aware)", "routing_benchmark.csv"),
        ("Maliyetli kayan yeniden yerleştirme (re-slotting)" if tr else "Costed rolling re-slotting study", "reslotting_study.csv"),
        ("Dalga, bölge toplama, paylaşımlı işgücü ve ikmal" if tr else "Waves, zone picking, shared labor & replenishment", "operations_study.csv"),
    ]
    available_p5 = [(title, get_report(fname)) for title, fname in phase5_tables]
    if any(df is not None for _, df in available_p5):
        st.divider()
        st.markdown(f"#### {t('rs_phase5_h', lang)}")
        st.caption(t("rs_phase5_help", lang))
        for title, df in available_p5:
            if df is not None:
                st.markdown(f"*{title}*")
                st.dataframe(df.round(4), use_container_width=True, hide_index=True)

    # ---------------- phase 6 bottleneck remediation & B2C vs B2B ----------------
    phase6_tables = [
        ("Darboğaz iyileştirme (dengeli bölge & proaktif ikmal)" if tr else "Bottleneck remediation (balanced zones & proactive s,S)", "bottleneck_remediation.csv"),
        ("B2C e-ticaret vs B2B toptancı profili" if tr else "B2C e-commerce vs B2B wholesale profile study", "b2c_vs_b2b_study.csv"),
    ]
    available_p6 = [(title, get_report(fname)) for title, fname in phase6_tables]
    if any(df is not None for _, df in available_p6):
        st.divider()
        st.markdown(f"#### {t('rs_phase6_h', lang)}")
        st.caption(t("rs_phase6_help", lang))
        for title, df in available_p6:
            if df is not None:
                st.markdown(f"*{title}*")
                st.dataframe(df.round(4), use_container_width=True, hide_index=True)

    # ---------------- standalone executive report export ----------------
    st.divider()
    st.markdown(f"#### {t('rs_exec_report_h', lang)}")
    exec_data = build_executive_report_data()
    ex1, ex2 = st.columns(2)
    ex1.download_button(
        t("rs_exec_dl_html", lang),
        data=render_executive_html(exec_data, lang=lang).encode("utf-8"),
        file_name=f"executive_report_{lang}.html",
        mime="text/html",
    )
    ex2.download_button(
        t("rs_exec_dl_md", lang),
        data=render_executive_markdown(exec_data, lang=lang).encode("utf-8"),
        file_name=f"executive_report_{lang}.md",
        mime="text/markdown",
    )


@st.cache_data(show_spinner=False)
def _cached_whatif(
    n_pickers: int,
    n_load_teams: int,
    release_horizon_h: float,
    staging_capacity: int,
    slotting: str,
    dispatch: str,
    batching: str,
    routing: str,
    loading: str,
    cross_train_loading: bool,
    use_planned_waves: bool,
    zone_picking: bool,
    zone_strategy: str,
    shared_putaway_labor: bool,
    replenishment_enabled: bool,
    proactive_replenishment: bool,
    eval_days: int,
):
    tables = get_tables()
    context = get_context()
    return run_whatif_comparison(
        tables,
        context,
        n_pickers=n_pickers,
        n_load_teams=n_load_teams,
        release_horizon_h=release_horizon_h,
        staging_capacity=staging_capacity,
        slotting=slotting,
        dispatch=dispatch,
        batching=batching,
        routing=routing,
        loading=loading,
        cross_train_loading=cross_train_loading,
        wave_schedule_h=(6.0, 10.0, 14.0, 18.0) if use_planned_waves else None,
        zone_picking=zone_picking,
        zone_strategy=zone_strategy,
        shared_putaway_labor=shared_putaway_labor,
        replenishment_enabled=replenishment_enabled,
        proactive_replenishment=proactive_replenishment,
        eval_days=eval_days,
    )


@st.cache_data(show_spinner=False)
def _cached_replay_html(source: str, scenario: str, days: int):
    tables = get_tables() if source in ("live", "compare") else None
    context = get_context() if source in ("live", "compare") else None
    if source == "compare":
        return build_dashboard_comparison_replay_html(tables, context, days=days)
    return build_dashboard_replay_html(source=source, tables=tables, context=context, scenario=scenario, days=days)


def view_whatif(lang: str, tables, context):
    st.subheader(t("wi_h", lang))
    st.markdown(t("wi_intro", lang))
    tr = lang == "tr"

    if context is None:
        st.warning(t("artifacts_missing", lang))
        return

    c1, c2, c3, c4 = st.columns(4)
    n_pickers = c1.slider("Toplayıcı sayısı" if tr else "Pickers", 2, 8, int(CONFIG.picking.n_pickers))
    n_load_teams = c2.slider("Yükleme ekibi" if tr else "Load teams", 1, 4, int(CONFIG.truck.n_load_teams))
    release_h = c3.slider("Dalga penceresi (sa)" if tr else "Release horizon (h)", 8.0, 36.0, float(CONFIG.policy.release_horizon_h), 2.0)
    staging_cap = c4.slider("Staging kapasitesi" if tr else "Staging capacity", 150, 450, int(CONFIG.truck.staging_capacity_orders), 25)

    p1, p2, p3, p4, p5 = st.columns(5)
    slotting = p1.selectbox("Yerleştirme" if tr else "Slotting", ["urgency", "affinity_0.5", "abc"])
    dispatch = p2.selectbox("Sevkiyat" if tr else "Dispatch", ["triage", "edd", "least_slack", "fifo"])
    batching = p3.selectbox("Gruplama" if tr else "Batching", ["savings", "sequential"])
    routing = p4.selectbox("Rota" if tr else "Routing", ["nn_2opt", "nn_or_opt", "s_shape"])
    loading = p5.selectbox("Yükleme" if tr else "Loading", ["triage", "fifo"])

    opt1, opt2 = st.columns([1, 1])
    cross_train = opt1.checkbox("Çapraz eğitim (rampa desteği)" if tr else "Cross-train pickers to assist dock", value=False)
    eval_days = opt2.selectbox("Simülasyon penceresi (gün)" if tr else "Evaluation window (days)", [5, 7, 14], index=1)

    with st.expander("Faz 5–6 operasyonel gerçekçilik ayarları" if tr else "Phase 5–6 operational realism options"):
        o1, o2, o3, o4 = st.columns(4)
        use_planned_waves = o1.checkbox("4× planlı dalga salınımı" if tr else "4x planned waves", value=False)
        zone_picking = o2.checkbox("2-bölge toplama" if tr else "2-zone picking", value=False)
        shared_labor = o3.checkbox("Paylaşımlı mal kabul işgücü" if tr else "Shared putaway labor", value=False)
        replenishment = o4.checkbox("Raf ikmali (replenishment)" if tr else "Reserve replenishment", value=False)
        o5, o6 = st.columns(2)
        zone_strategy = o5.selectbox(
            "Bölge stratejisi" if tr else "Zone strategy",
            ["load_balanced", "contiguous"],
            disabled=not zone_picking,
        )
        proactive_replen = o6.checkbox(
            "Proaktif (s, S) arka plan ikmali" if tr else "Proactive (s, S) background replenishment",
            value=False,
            disabled=not replenishment,
        )

    if st.button(t("wi_run", lang), type="primary"):
        with st.spinner("Simülasyon koşuyor..." if tr else "Running simulation..."):
            st.session_state["whatif_res"] = _cached_whatif(
                n_pickers, n_load_teams, release_h, staging_cap,
                slotting, dispatch, batching, routing, loading, cross_train,
                use_planned_waves, zone_picking, zone_strategy, shared_labor,
                replenishment, proactive_replen, eval_days,
            )

    res = st.session_state.get("whatif_res")
    base_ot = 0.8632
    opt_ot = 0.9758
    if res is not None:
        base_k = res["baseline"]
        cust_k = res["custom"]
        base_ot = float(base_k["on_time_rate"])
        opt_ot = float(cust_k["on_time_rate"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Zamanında (Taban)" if tr else "On-time (Baseline)",
            f"{base_ot:.2%}",
        )
        m2.metric(
            "Zamanında (Özel)" if tr else "On-time (Custom)",
            f"{opt_ot:.2%}",
            f"{100 * (opt_ot - base_ot):+.2f} pp",
        )
        m3.metric(
            "Mesafe / satır" if tr else "Distance / line",
            f"{cust_k['distance_per_line_m']:.2f} m",
            f"{cust_k['distance_per_line_m'] - base_k['distance_per_line_m']:+.2f} m",
            delta_color="inverse",
        )
        m4.metric(
            "Toplayıcı doluluğu" if tr else "Picker utilisation",
            f"{cust_k.get('picker_utilisation', 0.0):.1%}",
        )

    st.divider()
    st.markdown(f"#### {t('wi_roi_h', lang)}")
    st.caption(t("wi_roi_help", lang))

    r1, r2, r3, r4 = st.columns(4)
    orders_day = r1.number_input("Sipariş / gün" if tr else "Orders / day", 50.0, 1000.0, float(CONFIG.demand.base_orders_per_day), 25.0)
    sla_pen = r2.number_input("Geç sipariş SLA cezası ($)" if tr else "Late order penalty ($)", 1.0, 500.0, 25.0, 5.0)
    hourly_wage = r3.number_input("Saatlik işçilik maliyeti ($)" if tr else "Hourly labor cost ($)", 5.0, 150.0, 22.0, 1.0)
    cap_gain = r4.number_input("Kapasite kazancı (%)" if tr else "Throughput gain (%)", 0.0, 100.0, 43.0, 1.0)

    roi = compute_roi(
        orders_per_day=orders_day,
        baseline_on_time=base_ot,
        optimized_on_time=opt_ot,
        late_penalty_per_order=sla_pen,
        picker_hourly_cost=hourly_wage,
        n_pickers_baseline=int(CONFIG.picking.n_pickers),
        n_pickers_custom=n_pickers,
        n_load_teams_baseline=int(CONFIG.truck.n_load_teams),
        n_load_teams_custom=n_load_teams,
        capacity_gain_pct=cap_gain,
    )

    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Önlenen geç sipariş / yıl" if tr else "Avoided misses / yr", f"{roi['annual_misses_avoided']:,.0f}")
    rc2.metric("Yıllık SLA tasarrufu" if tr else "Annual SLA savings", f"${roi['annual_sla_savings']:,.0f}")
    rc3.metric("Net yıllık değer" if tr else "Net annual value", f"${roi['net_annual_value']:,.0f}")
    rc4.metric(
        "Eşdeğer kapasite değeri" if tr else "Unlocked capacity value",
        f"${roi['capacity_avoided_labor_value']:,.0f}",
        f"+{roi['equivalent_pickers_saved']:.2f} " + ("toplayıcı" if tr else "pickers"),
    )


def view_replay3d(lang: str, tables, context):
    st.subheader(t("r3d_h", lang))
    st.markdown(t("r3d_intro", lang))
    tr = lang == "tr"

    src_choice = st.radio(
        "Kaynak" if tr else "Replay source",
        options=["fixture", "live", "compare"],
        format_func=lambda k: (
            ("Örnek kontrat günü (replay_mini)" if tr else "Contract fixture (replay_mini)")
            if k == "fixture"
            else (
                ("Canlı 1 günlük simülasyon" if tr else "Live 1-day simulation")
                if k == "live"
                else ("Yan Yana Karşılaştırma (Taban vs Optimize)" if tr else "Side-by-Side (Baseline vs Optimised)")
            )
        ),
        horizontal=True,
    )

    dl_name = "warehouse_replay_3d.html"
    dl_label = t("r3d_download", lang)
    if src_choice == "fixture":
        html_str, bundle = _cached_replay_html("fixture", "fixture", 1)
    elif src_choice == "compare":
        if context is None:
            st.warning(t("artifacts_missing", lang))
            return
        if st.button(t("r3d_build_compare", lang), type="primary"):
            with st.spinner("Yan yana 3B karşılaştırma üretiliyor..." if tr else "Building side-by-side 3D comparison..."):
                st.session_state["replay3d_compare"] = _cached_replay_html("compare", "compare", 1)
        cmp_pair = st.session_state.get("replay3d_compare")
        if cmp_pair is None:
            st.info("Karşılaştırma için yukarıdaki düğmeye basın veya `replay_mini` örneğini seçin." if tr else "Click the button above to render a side-by-side comparison, or switch to the contract fixture.")
            return
        html_str, bundle = cmp_pair
        dl_name = "compare_replay.html"
        dl_label = t("r3d_dl_compare", lang)
    else:
        if context is None:
            st.warning(t("artifacts_missing", lang))
            return
        scen = st.selectbox("Senaryo" if tr else "Scenario", ["optimized", "baseline"])
        if st.button(t("r3d_build_live", lang), type="primary"):
            with st.spinner("Olay günlüğü ve 3B tekrar üretiliyor..." if tr else "Building event log & 3D replay..."):
                st.session_state["replay3d_live"] = _cached_replay_html("live", scen, 1)
        live_pair = st.session_state.get("replay3d_live")
        if live_pair is None:
            st.info("Canlı tekrar için yukarıdaki düğmeye basın veya `replay_mini` örneğini seçin." if tr else "Click the button above to render a live 1-day replay, or switch to the contract fixture.")
            return
        html_str, bundle = live_pair

    components.html(html_str, height=700, scrolling=False)
    st.download_button(
        dl_label,
        data=html_str.encode("utf-8"),
        file_name=dl_name,
        mime="text/html",
    )


def view_erp_upload(lang: str, tables, context):
    st.subheader(t("erp_h", lang))
    st.markdown(t("erp_intro", lang))
    tr = lang == "tr"

    template_bytes = build_erp_template_zip()
    st.download_button(
        t("erp_dl_template", lang),
        data=template_bytes,
        file_name="erp_sample_template.zip",
        mime="application/zip",
    )

    u1, u2 = st.columns([2, 1])
    uploaded_files = u1.file_uploader(
        t("erp_uploader", lang),
        type=["zip", "csv"],
        accept_multiple_files=True,
    )
    mapping_file = u2.file_uploader(
        t("erp_mapping_uploader", lang),
        type=["yaml", "yml", "json"],
        accept_multiple_files=False,
    )

    if not uploaded_files:
        return

    file_map = {f.name: f.getvalue() for f in uploaded_files}
    mapping_bytes = mapping_file.getvalue() if mapping_file is not None else None
    loaded = load_erp_uploads(file_map, mapping_bytes=mapping_bytes)

    if loaded["missing_tables"]:
        st.error(f"{t('erp_missing', lang)} {', '.join(loaded['missing_tables'])}")
        return

    st.success(t("erp_valid_ok", lang))
    counts_df = pd.DataFrame(
        [{"table": k, "rows": v} for k, v in loaded["counts"].items()]
    )
    st.dataframe(counts_df, use_container_width=True, hide_index=True)

    if loaded["rejects"]:
        with st.expander(f"{t('erp_rejects_h', lang)} ({len(loaded['rejects'])})"):
            st.dataframe(pd.DataFrame(loaded["rejects"]), use_container_width=True, hide_index=True)

    e1, e2, e3, e4 = st.columns(4)
    erp_dispatch = e1.selectbox("Sevkiyat (ERP)" if tr else "Dispatch (ERP)", ["triage", "edd", "fifo"])
    erp_batching = e2.selectbox("Gruplama (ERP)" if tr else "Batching (ERP)", ["savings", "sequential"])
    erp_routing = e3.selectbox("Rota (ERP)" if tr else "Routing (ERP)", ["nn_2opt", "nn_or_opt", "s_shape"])
    erp_loading = e4.selectbox("Yükleme (ERP)" if tr else "Loading (ERP)", ["triage", "fifo"])

    if st.button(t("erp_run_btn", lang), type="primary"):
        with st.spinner("ERP optimizasyonu çalışıyor..." if tr else "Running ERP optimization pipeline..."):
            st.session_state["erp_pipeline_res"] = run_erp_optimization_pipeline(
                loaded["engine_frames"],
                dispatch=erp_dispatch,
                batching=erp_batching,
                routing=erp_routing,
                loading=erp_loading,
            )

    res = st.session_state.get("erp_pipeline_res")
    if res is None:
        return

    st.markdown(f"#### {t('erp_summary_h', lang)}")
    base_s = res["baseline_summary"]
    opt_s = res["optimised_summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Zamanında (Taban)" if tr else "On-time (Baseline)", f"{base_s['on_time_rate']:.2%}")
    m2.metric(
        "Zamanında (Optimize)" if tr else "On-time (Optimised)",
        f"{opt_s['on_time_rate']:.2%}",
        f"{100 * (opt_s['on_time_rate'] - base_s['on_time_rate']):+.2f} pp",
    )
    m3.metric(
        "Mesafe / satır" if tr else "Distance / line",
        f"{opt_s['distance_per_line_m']:.2f} m",
        f"{opt_s['distance_per_line_m'] - base_s['distance_per_line_m']:+.2f} m",
        delta_color="inverse",
    )
    m4.metric(t("erp_reloc_metric", lang), str(res["n_relocations"]))

    st.download_button(
        t("erp_dl_export", lang),
        data=res["erp_export_zip_bytes"],
        file_name="erp_optimised_outputs.zip",
        mime="application/zip",
    )

    with st.expander(t("erp_slotting_preview_h", lang)):
        st.dataframe(res["new_slotting_df"].head(50), use_container_width=True, hide_index=True)

    st.markdown(f"#### {t('erp_replay_h', lang)}")
    components.html(res["replay_html"], height=620, scrolling=False)


# ----------------------------------------------------------------------


def main():
    apply_matplotlib_style()
    st.markdown(CSS, unsafe_allow_html=True)

    if "lang" not in st.session_state:
        st.session_state["lang"] = "tr"

    with st.sidebar:
        st.markdown("### 📦 " + t("app_title", st.session_state["lang"]))
        # `key="lang"` binds the widget to session_state, which already holds the
        # Turkish default set above; passing `index` as well would fight it.
        lang = st.radio(
            t("language", st.session_state["lang"]),
            options=list(LANGUAGES.keys()),
            format_func=lambda code: LANGUAGES[code],
            horizontal=True,
            key="lang",
        )

        tables = get_tables()
        context = get_context()
        cfg = CONFIG.warehouse

        st.divider()
        st.markdown(f"**{t('sidebar_facility', lang)}**")
        st.metric(t("slots", lang), f"{len(tables['warehouse_slots']):,}")
        st.metric(t("skus", lang), f"{len(tables['sku_catalog']):,}")
        st.metric(t("orders_window", lang), f"{len(tables['orders']):,}")
        st.metric(
            t("occupancy", lang),
            f"{100 * len(tables['sku_catalog']) / len(tables['warehouse_slots']):.0f}%",
        )
        st.caption(
            f"{cfg.n_aisles} × {cfg.bays_per_aisle} × {cfg.levels} · "
            f"{cfg.n_cross_aisles} "
            + ("çapraz koridor" if lang == "tr" else "cross aisles")
        )
        meta = tables["_meta"].iloc[0]
        st.caption(f"{t('calibration_source', lang)}: **{meta['calibration_source']}**")
        if context is None:
            st.error(t("artifacts_missing", lang))
        elif getattr(context, "is_lightweight", False):
            st.caption(t("cold_start_note", lang))

    st.title(t("app_title", lang))
    st.caption(t("app_subtitle", lang))

    tabs = st.tabs([
        t("tab_overview", lang),
        t("tab_warehouse", lang),
        t("tab_placement", lang),
        t("tab_evacuation", lang),
        t("tab_journey", lang),
        t("tab_map", lang),
        t("tab_putaway", lang),
        t("tab_whatif", lang),
        t("tab_erp", lang),
        t("tab_replay3d", lang),
        t("tab_results", lang),
    ])
    views = (
        view_overview, view_warehouse, view_placement, view_evacuation,
        view_journey, view_optimization_map, view_putaway,
        view_whatif, view_erp_upload, view_replay3d, view_results,
    )
    for tab, view in zip(tabs, views):
        with tab:
            view(lang, tables, context)


if __name__ == "__main__":
    main()
