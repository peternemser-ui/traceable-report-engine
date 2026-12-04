"""The client-facing report, generated from the run rather than hand-authored.

Splitting responsibility is the whole design:

    the machine writes   every number, table, figure, limit and verdict, drawn
                         from the QC record so it cannot drift from the data
    a person writes      the geological reading - what the anomaly *is* - as an
                         optional markdown sidecar next to the survey config

A survey with no narrative file still produces a complete, honest report: the
interpretation section says what was measured and states plainly that no
interpretation has been authored yet. A survey with one reads as a finished
document. Nothing in between requires touching HTML.

Figures are discovered from what `render_all` actually wrote, so a product that
was skipped (no inversion, no imagery, no logs) simply drops out of the report
instead of leaving a broken image.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import base64
import datetime as dt
import io
import json
import re

import numpy as np
import pandas as pd

TEMPLATE_DIR = Path(__file__).parent / "templates"
DEFAULT_TEMPLATE = "report.html.j2"

# logical slot -> (relative path, alt text). Missing files are skipped silently:
# a survey without an inversion or without imagery is a normal survey.
FIGURES = {
    # Optional, block-specific plates drawn outside the pipeline and dropped into
    # maps/ before `report` runs. pack_figures skips any slot whose file is absent,
    # so a block that has no such plate is unaffected.
    "custom1":      ("maps/90_custom1.png", "Block-specific plate"),
    "custom2":      ("maps/91_custom2.png", "Block-specific plate"),
    "locator":      ("maps/00a_locator.png", "Locator: state, 25-mile radius and the survey block"),
    "location":     ("maps/00_location_and_outline.png", "Survey outline and flight lines on satellite imagery"),
    "coverage":     ("maps/01_coverage_and_outline.png", "Flight line coverage and derived survey boundary"),
    "flightpath":   ("maps/02a_flight_path.png", "Flight path, direction of travel, and profiles along the flight"),
    "acqstats":     ("maps/02b_acquisition_stats.png", "Distributions of height, clearance, speed, noise and attitude"),
    "qc":           ("maps/02_acquisition_qc.png", "Acquisition quality control by flight"),
    "tmi":          ("maps/03_tmi.png", "Total magnetic intensity"),
    "residual":     ("maps/04_residual.png", "Residual magnetic intensity"),
    "rtp":          ("maps/05_rtp.png", "Reduced to pole"),
    "vd1":          ("maps/07_1vd.png", "First vertical derivative"),
    "thg":          ("maps/09_thg.png", "Total horizontal gradient"),
    "as":           ("maps/10_analytic_signal.png", "Analytic signal amplitude"),
    "tilt":         ("maps/11_tilt.png", "Tilt derivative"),
    "shallow":      ("maps/16_residual_shallow.png", "Shallow residual, near-surface component"),
    "susc":         ("maps/17_susceptibility.png", "Apparent magnetic susceptibility"),
    "spi":          ("maps/18_spi.png", "Source parameter imaging depth"),
    "uc":           ("maps/30_upward_continuation.png", "Upward continuation ladder"),
    "euler":        ("maps/31_euler_depth_solutions.png", "Euler deconvolution depth solutions"),
    "spectrum":     ("maps/32_radial_power_spectrum.png", "Radially averaged power spectrum"),
    "shallow_img":  ("maps/33_residual_shallow_on_imagery.png", "Shallow residual over satellite imagery"),
    "nextflights":  ("maps/41_next_flights.png", "Proposed next-flight blocks over the shallow residual"),
    "as_img":       ("maps/34_analytic_signal_on_imagery.png", "Analytic signal over satellite imagery"),
    "chanplan":     ("maps/35_channel_axis.png", "Traced channel axis, margins and section locations"),
    "terrain":      ("maps/36_terrain.png", "Ground elevation, slope and modelled terrain magnetic effect"),
    "spaceweather": ("maps/37_space_weather.png", "Planetary Kp around the survey window"),
    "nearsurface":  ("maps/38_near_surface_slices.png", "Susceptibility slices through the near-surface interval"),
    "nearmap":      ("maps/39_near_surface_map.png", "Near-surface map: mean susceptibility over the shallow interval"),
    "neariso":      ("maps/40_near_surface_isometric.png", "Near-surface interval in three dimensions"),
    "chanlong":     ("sections/channel_long_section.png", "Long section down the channel axis"),
    "sectionpanel": ("sections/channel_sections_panel.png", "All cross sections on shared scales"),
    "fence":        ("sections/channel_fence.png", "Oblique fence diagram of the cross sections"),
    "iso":          ("sections/channel_isometric.png", "Isometric view: ground surface, section slabs and channel body"),
    "xsA":          ("sections/channel_xs_A.png", "Cross section A"),
    "xsB":          ("sections/channel_xs_B.png", "Cross section B"),
    "xsC":          ("sections/channel_xs_C.png", "Cross section C"),
    "xsD":          ("sections/channel_xs_D.png", "Cross section D"),
    "xsE":          ("sections/channel_xs_E.png", "Cross section E"),
    "xsF":          ("sections/channel_xs_F.png", "Cross section F"),
}

# narrative slots a person may author. Any not supplied fall back to a machine
# summary, and the report says which is which.
NARRATIVE_SLOTS = ("headline", "summary", "findings", "setting", "northern",
                   "interpretation", "nextflights", "platform", "recommendation",
                   "limitations", "closing")

M_PER_FT = 0.3048
HA_PER_ACRE = 0.40468564224


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def pack_figures(out_dir: Path, max_width: int = 1150, quality: int = 72,
                 wide: dict | None = None) -> dict:
    """Base64 JPEG for every figure that exists, keyed by slot."""
    from PIL import Image
    out_dir = Path(out_dir)
    wide = wide or {"locator": 1500, "fence": 1400, "sectionpanel": 1400, "iso": 1500,
                    "neariso": 1500, "custom1": 1800, "custom2": 1800}
    packed = {}
    for slot, (rel, alt) in FIGURES.items():
        p = out_dir / rel
        if not p.exists():
            continue
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        cap = wide.get(slot, max_width)
        if im.width > cap:
            im = im.resize((cap, max(int(im.height * cap / im.width), 1)),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
        packed[slot] = {"data": "data:image/jpeg;base64,"
                                + base64.b64encode(buf.getvalue()).decode(),
                        "alt": alt, "path": rel}
    return packed


# --------------------------------------------------------------------------
# narrative
# --------------------------------------------------------------------------
def load_narrative(path, required: bool = False) -> dict:
    """Author-written prose, as markdown split on `## slot` headings.

    Deliberately not YAML: the person writing the interpretation should be
    writing paragraphs, not quoting strings.

    `required` marks the difference between no narrative being configured, which
    is normal, and one being configured but absent, which is a typo or a moved
    file. The second case must not pass quietly: it would produce a report saying
    "interpretation not yet authored" that looks finished enough to send.
    """
    p = Path(path) if path else None
    if p is not None and required and not p.exists():
        raise FileNotFoundError(
            f"narrative configured but not found: {p}. Fix report.narrative or "
            f"remove it; a report must not silently ship without its interpretation.")
    if not p or not p.exists():
        return {}
    import markdown as _md
    # `tables` so a narrative can lay a coverage or per-segment breakdown out as a
    # table instead of a paragraph of pipes; `sane_lists` so a numbered
    # recommendation list survives a paragraph break inside an item. The report
    # stylesheet already styles a bare <table>, so nothing else is needed.
    _MD_EXT = ["tables", "sane_lists"]
    text = p.read_text(encoding="utf8")
    out, slot, buf = {}, None, []
    for line in text.splitlines():
        m = re.match(r"^##\s+([A-Za-z_][A-Za-z0-9_ -]*)\s*$", line)
        if m:
            if slot and buf:
                out[slot] = _md.markdown("\n".join(buf).strip(), extensions=_MD_EXT)
            slot = m.group(1).strip().lower().replace(" ", "_").replace("-", "_")
            buf = []
        elif slot:
            buf.append(line)
    if slot and buf:
        out[slot] = _md.markdown("\n".join(buf).strip(), extensions=_MD_EXT)
    return {k: v for k, v in out.items() if k in NARRATIVE_SLOTS and v.strip()}


# --------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------
def _f(v, nd=1, dash="—"):
    """Format a number for display, or a dash when it genuinely is not known."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(x):
        return dash
    return f"{x:,.{nd}f}"


def _xover(d: dict | None) -> dict:
    """A crossover-statistics dict with every key the template asks for.

    Zero crossings is a legitimate outcome - a block flown without tie lines has
    no line intersections - and it must render as a dash, not raise.
    """
    d = dict(d or {})
    for k in ("rms_nT", "mean_abs_nT", "p90_abs_nT"):
        d.setdefault(k, None)
    d.setdefault("n", 0)
    return d


def _num_or_none(v):
    """Float, or None for anything that is not a finite number."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _pct(a, b):
    try:
        return 100.0 * float(a) / float(b)
    except (TypeError, ValueError, ZeroDivisionError):
        return float("nan")


def _nextflights_cfg(cfg) -> dict:
    """The next-flight geometry defaults, for the report's own stat tiles.

    Read off the dataclass rather than through `cfg.to_dict()`, so a caller that
    hands `build_context` a stand-in config object - which the tests do - is not
    required to implement serialisation just to render a report.
    """
    nf = getattr(cfg, "nextflights", None)
    if nf is None:
        return {}
    keys = ("enabled", "height_m", "spacing_m", "tie_spacing_m", "speed_ms",
            "endurance_min", "turn_overhead")
    return {k: getattr(nf, k, None) for k in keys}


def build_context(R, cfg, out_dir: Path, narrative: dict | None = None) -> dict:
    """Everything the template needs, derived once from the run."""
    qc = R.get("qc", {}) or {}
    geom = qc.get("geometry", {}) or {}
    cov = qc.get("coverage", {}) or {}
    terr = qc.get("terrain", {}) or {}
    flog = (terr.get("flight_log") or {}) if isinstance(terr, dict) else {}
    sw = qc.get("space_weather", {}) or {}
    ch = qc.get("channel", {}) or {}
    tonnes = qc.get("tonnage", {}) or {}
    cult = qc.get("cultural", {}) or {}
    audit = qc.get("guideline_audit", {}) or {}
    legal = R.get("legal") or {}
    rid = R.get("report_id")

    spacing = float(R.get("spacing") or geom.get("line_spacing_m") or float("nan"))
    area_ha = float(R.get("area_ha") or cov.get("area_ha") or float("nan"))
    agl = R.get("agl")
    agl_measured = bool(flog.get("available"))

    # ---- clearance, from the best source available
    clearance = {
        "median_m": agl,
        "measured": agl_measured,
        "source": terr.get("source") or ("DEM" if terr else None),
        "std_m": (flog.get("agl_std_m") if agl_measured else terr.get("agl_std_m")),
        "p5_95": (flog.get("agl_p5_50_95") if agl_measured else terr.get("agl_p5_50_95")),
        "coverage_pct": flog.get("coverage_pct"),
        "drape_pct": (flog.get("drape_pct_of_height") if agl_measured
                      else terr.get("drape_pct_of_height")),
        "drape_quality": (flog.get("drape_quality") if agl_measured
                          else terr.get("drape_quality")),
        "dem_bias_m": (terr.get("dem_bias") or {}).get("dem_minus_log_median_m"),
    }

    # ---- what the geometry can resolve. These bounds hold for any survey and
    # are the honest frame for every "we did not find X" statement.
    lines_across = (ch.get("width_p10_50_90", [None, None, None])[1] / spacing
                    if ch.get("width_p10_50_90") and np.isfinite(spacing) else None)
    resolution = {
        "line_spacing_m": spacing,
        "along_line_m": geom.get("along_line_m"),
        "clearance_m": agl,
        "cell_m": cov.get("cell_size_m"),
        "min_resolvable_m": spacing,
        "lines_across_target": lines_across,
    }

    # ---- depth model, below datum and below ground
    def depth_row(label, below_datum, basis, tag, tag_class):
        bg = (below_datum - agl) if (below_datum is not None and agl) else None
        return {"label": label, "below_datum": below_datum, "below_ground": bg,
                "basis": basis, "tag": tag, "tag_class": tag_class}

    spec = R.get("spectrum") or {}
    ens = spec.get("ensembles") if isinstance(spec, dict) else None
    depths = []
    if ch.get("depth_spi_bg_p10_50_90"):
        depths.append({"label": "SPI", "below_ground": ch["depth_spi_bg_p10_50_90"][1],
                       "below_datum": (ch.get("depth_spi_p10_50_90") or [None] * 3)[1],
                       "basis": "local wavenumber maxima along the axis",
                       "tag": "Relative only", "tag_class": "warn"})
    if ch.get("depth_euler_bg_p10_50_90"):
        depths.append({"label": "Euler, SI = 3",
                       "below_ground": ch["depth_euler_bg_p10_50_90"][1],
                       "below_datum": (ch.get("depth_euler_p10_50_90") or [None] * 3)[1],
                       "basis": "corridor medians along the axis",
                       "tag": "Quantitative", "tag_class": "ok"})
    if ch.get("depth_tilt_bg_p10_50_90"):
        depths.append({"label": "Tilt-depth",
                       "below_ground": ch["depth_tilt_bg_p10_50_90"][1],
                       "below_datum": (ch.get("depth_tilt_p10_50_90") or [None] * 3)[1],
                       "basis": "half-distance between the ±45° tilt contours",
                       "tag": "Edge depth", "tag_class": "warn"})
    for e in (ens or []):
        depths.append({"label": f"Spectral, {e.get('wavelength_lo_m', 0):.0f}–"
                                f"{e.get('wavelength_hi_m', 0):.0f} m band",
                       "below_datum": e.get("depth_m"), "below_ground": None,
                       "basis": f"R² {e.get('r2', float('nan')):.3f}",
                       "tag": "Block average", "tag_class": "ok"})

    # ---- tables straight from the run
    # picks carry projected coordinates; geographic ones are added at export time,
    # and the report needs both so a reader can walk to a target
    hot = R.get("hotspots")
    if isinstance(hot, pd.DataFrame) and len(hot) and "lat" not in hot.columns:
        try:
            from pyproj import Transformer
            tr = Transformer.from_crs(f"EPSG:{R.get('epsg')}", "EPSG:4326",
                                      always_xy=True)
            hot = hot.copy()
            hot["lon"], hot["lat"] = tr.transform(hot.e.values, hot.n.values)
        except Exception:
            pass
    hotspots = (hot.to_dict("records") if isinstance(hot, pd.DataFrame) and len(hot)
                else [])
    per_flight = R.get("per_flight")
    flights = (per_flight.to_dict("records")
               if isinstance(per_flight, pd.DataFrame) and len(per_flight) else [])

    chain = _correction_chain(qc)
    inventory = _inventory(out_dir)

    ctx = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "magsurvey_version": _version(),
        "brand": {"company": cfg.brand.company, "address": cfg.brand.address,
                  "client": cfg.report.client or cfg.brand.client,
                  "project": cfg.report.project or cfg.brand.project},
        "narrative_captions": dict(getattr(cfg.report, "captions", {}) or {}),
        "report": (rid.to_dict() if rid is not None else
                   {"number": "", "revision": "", "full": "", "stem": "report",
                    "issued": dt.date.today().isoformat()}),
        "survey": {
            "name": cfg.survey.name,
            "epsg": R.get("epsg"),
            "datum_m": R.get("datum"),
            "area_ha": area_ha,
            "area_acres": area_ha / HA_PER_ACRE if np.isfinite(area_ha) else None,
            "n_lines": geom.get("n_lines"),
            "line_km": cov.get("line_km"),
            "spacing_m": spacing,
            "along_line_m": geom.get("along_line_m"),
            "speed_ms": geom.get("speed_ms"),
            "cell_m": cov.get("cell_size_m"),
            "n_flights": len(flights),
            "flown": _flown_dates(qc),
        },
        "legal": legal,
        "clearance": clearance,
        "resolution": resolution,
        "ingest": qc.get("ingest", {}),
        "stacking": qc.get("stacking", {}),
        "attitude": qc.get("attitude", {}),
        "chain": chain,
        "levelling": {
            # A survey with no tie lines has no crossings at all, and every one of
            # these dicts is then just {"n": 0}. The template asks them for rms_nT,
            # so the keys are filled with None here rather than left missing: None
            # formats as a dash, a missing key is an UndefinedError halfway through
            # rendering. `has_crossovers` is what the prose should branch on.
            "before": _xover(qc.get("crossover_before")),
            "after": _xover(qc.get("crossover_after")),
            "final": _xover(qc.get("crossover_final")),
            "datum": _xover(qc.get("crossover_datum")),
            "has_crossovers": bool((qc.get("crossover_before") or {}).get("n")
                                   or (qc.get("crossover_datum") or {}).get("n")),
            "on_drape": (qc.get("altitude_normalisation") or {}).get("method", "").startswith("none"),
            "dc_offset": qc.get("dc_offset", {}),
            "microlevel": qc.get("microleveling", {}),
        },
        "flight_state": qc.get("flight_state", {}) or {},
        "base": qc.get("base_station", {}),
        "tie_lines": qc.get("tie_lines", {}) or {},
        "flights": flights,
        "space_weather": sw,
        "terrain": terr,
        "channel": ch,
        "cultural": cult,
        "tonnage": qc.get("tonnage", {}) or {},
        "nearsurface": qc.get("nearsurface", {}) or {},
        "next_flights": qc.get("next_flights", []) or [],
        "nextflights_cfg": _nextflights_cfg(cfg),
        "excluded_lines": qc.get("excluded_lines", {}) or {},
        "hotspots": hotspots,
        "depths": depths,
        "audit": audit,
        "inventory": inventory,
        "qc": qc,
        "narrative": narrative or {},
        "figures": {},           # filled by render()
        "has": {},               # filled by render()
    }
    ctx["diurnal_swing_nT"] = _diurnal_swing(flights)
    return ctx


def _version() -> str:
    try:
        from . import __version__
        return __version__
    except Exception:
        return "unknown"


def _long_date(value) -> str:
    """`7 August 2026`, without the %-d / %#d platform split."""
    try:
        t = pd.Timestamp(value)
    except Exception:
        return str(value)
    return f"{t.day} {t.strftime('%B %Y')}"


def _flown_dates(qc: dict) -> str:
    days = (qc.get("base_station") or {}).get("flight_days") or []
    if not days:
        return ""
    if len(days) == 1:
        return _long_date(days[0])
    return f"{_long_date(days[0])} to {_long_date(days[-1])}"


def _diurnal_swing(flights) -> float:
    v = [f.get("offset_vs_first_nT") for f in flights
         if f.get("offset_vs_first_nT") is not None]
    return (max(v) - min(v)) if len(v) > 1 else float("nan")


def _correction_chain(qc: dict) -> list:
    """The processing stages that actually ran, each with its own evidence."""
    rows = []

    def add(name, removes, before=None, after=None, note=""):
        rows.append({"name": name, "removes": removes, "before": before,
                     "after": after, "note": note})

    g = qc.get("gain") or {}
    if g:
        add("Sensor gain", "logger scale error, solved against IGRF",
            note=f"ratio {_f(g.get('ratio'), 3)} → {g.get('mode', '')}")
    ri = qc.get("rotation_invariance") or {}
    if ri:
        sp = [v.get("F_ptp") for v in ri.values() if isinstance(v, dict)]
        add("Rotation invariance", "separates gain error from hard-iron offset",
            note=f"|B| spread {_f(min(sp), 1)}–{_f(max(sp), 1)} nT" if sp else "")
    tl = qc.get("tolles_lawson") or {}
    if tl.get("noise_before_nT") is not None:
        src = tl.get("fit_source", "manoeuvre")
        add("Tolles-Lawson compensation",
            "platform interference: permanent, induced, eddy"
            + (" — fitted in-flight on the band-passed survey lines" if src == "survey" else ""),
            tl["noise_before_nT"], tl["noise_after_nT"],
            f"{_f(tl.get('improvement_ratio'), 1)}× improvement"
            + (f"; manoeuvre fit was {_f(tl['manoeuvre_fit'].get('improvement_ratio'), 1)}×"
               if src == "survey" and tl.get("manoeuvre_fit", {}).get("improvement_ratio") else ""))
    fs = qc.get("flight_state") or {}
    if fs.get("enabled"):
        c = fs.get("counts") or {}
        hc = fs.get("height_compensation") or {}
        drape = fs.get("drape") or {}
        add("Flight state",
            "climb-outs, turns, tilted fixes and ferry / return-to-home legs "
            f"({fs.get('policy', '')} policy)",
            note=f"{fs.get('survey_pct')}% of fixes on survey lines; "
                 f"{fs.get('removed_pct', 0)}% removed"
                 + (f", {fs.get('n_ferry_lines')} ferry line(s)"
                    if fs.get("n_ferry_lines") else ""))
        if hc.get("n_corrected"):
            add("Drape reduction",
                f"height above the flown drape, at {_f(hc.get('gradient_nT_per_m'), 3)} nT/m "
                f"({hc.get('gradient_source', '')})",
                note=f"{hc['n_corrected']:,} fixes moved onto the drape, "
                     f"{_f(hc.get('rms_correction_nT'), 2)} nT rms, "
                     f"{_f(hc.get('max_abs_correction_nT'), 2)} nT max; drape "
                     f"deviation p95 {drape.get('survey_p95_abs_m')} m")
    st = qc.get("stacking") or {}
    if st.get("per_sample_noise_nT") is not None:
        add("Stacking", f"random sensor noise, {st.get('stack_size', '')} samples per second",
            st["per_sample_noise_nT"], st.get("stacked_noise_nT"))
    bs = qc.get("base_station") or {}
    if bs:
        add("Diurnal correction", f"external field variation, {bs.get('observatory','')} reference",
            note=f"range {_f(bs.get('total_range_nT'))} nT, "
                 f"{_f(bs.get('coverage_pct'), 0)}% coverage")
    ig = qc.get("igrf_reference") or {}
    if ig:
        add("IGRF removal", "main field",
            note=f"F {_f(ig.get('F'))} nT, I {_f(ig.get('inclination'), 2)}°, "
                 f"D {_f(ig.get('declination'), 2)}°")
    cb, ca = qc.get("crossover_before") or {}, qc.get("crossover_after") or {}
    if cb.get("rms_nT") is not None:
        lv = qc.get("leveling") or {}
        add("Levelling", "flight-to-flight and line-to-line steps",
            cb["rms_nT"], ca.get("rms_nT"),
            f"{lv.get('lines_levelled', '')} lines, "
            f"{(qc.get('despike') or {}).get('spikes_flagged', 0)} spikes rejected")
    an = qc.get("altitude_normalisation") or {}
    if an.get("rms_before_nT") is not None:
        add("Altitude normalisation",
            f"{_f(an.get('alt_spread_m'))} m height spread, equivalent-source to datum",
            an["rms_before_nT"], an.get("rms_after_nT"), an.get("method", ""))
    ml = qc.get("microleveling") or {}
    if ml.get("rms_removed_nT") is not None:
        add("Microlevelling",
            f"residual line-parallel striping at {_f(ml.get('line_azimuth'))}°",
            note=f"removed {_f(ml['rms_removed_nT'], 2)} nT RMS")
    return rows


def _inventory(out_dir: Path) -> list:
    out_dir = Path(out_dir)
    spec = [("maps", "maps", "Map plates, one per product"),
            ("grids", "grids", "GeoTIFF and Surfer ASCII per gridded product"),
            ("gis", "gis", "KMZ, shapefiles, colour GeoTIFFs, GeoJSON"),
            ("sections", "sections", "Cross sections, long section and fence diagram"),
            ("data", "data", "Processed points, picks, solutions, channel stations")]
    rows = []
    for key, rel, desc in spec:
        d = out_dir / rel
        if not d.exists():
            continue
        n = sum(1 for p in d.rglob("*") if p.is_file())
        if n:
            rows.append({"dir": f"output/{rel}/", "count": n, "contents": desc})
    if (out_dir / "qc_report.json").exists():
        rows.append({"dir": "output/qc_report.json", "count": 1,
                     "contents": "Every number in this report, machine-readable"})
    return rows


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
def render(R, cfg, out_dir: Path, template: str = DEFAULT_TEMPLATE,
           narrative_path=None, extra_template_dir=None,
           narrative_required: bool | None = None) -> str:
    """Build the report HTML for a completed run."""
    from jinja2 import (ChainableUndefined, ChoiceLoader, Environment,
                        FileSystemLoader, select_autoescape)

    out_dir = Path(out_dir)
    required = ((narrative_path is not None) if narrative_required is None
                else narrative_required)
    narrative = load_narrative(narrative_path, required=required)
    ctx = build_context(R, cfg, out_dir, narrative)
    ctx["figures"] = pack_figures(out_dir)
    ctx["has"] = {k: (k in ctx["figures"]) for k in FIGURES}
    ctx["has"].update(
        channel=bool(ctx["channel"]),
        cultural=bool(ctx["cultural"]),
        tonnage=bool(ctx["tonnage"].get("available")),
        nearsurface=bool(ctx["nearsurface"].get("available")),
        space_weather=bool(ctx["space_weather"].get("available")),
        terrain=bool(ctx["terrain"]),
        legal=bool(ctx["legal"].get("available")),
        audit=bool(ctx["audit"].get("checks")),
        hotspots=bool(ctx["hotspots"]),
        next_flights=bool(ctx["next_flights"]) or bool(ctx["narrative"].get("nextflights")),
        northern=bool(ctx["narrative"].get("northern")),
        platform=bool(ctx["narrative"].get("platform")),
        excluded_lines=bool(ctx["excluded_lines"].get("removed")),
        depths=bool(ctx["depths"]),
        sections=any(ctx["figures"].get(k) for k in
                     ("sectionpanel", "fence", "xsA", "xsB", "xsC")),
    )

    dirs = [str(TEMPLATE_DIR)]
    if extra_template_dir:
        dirs.insert(0, str(extra_template_dir))
    # ChainableUndefined: surveys differ, and a QC key that one run produces and
    # another does not must render as a dash rather than abort the report. The
    # filters below turn undefined into an em dash at the point of display.
    env = Environment(loader=ChoiceLoader([FileSystemLoader(d) for d in dirs]),
                      autoescape=select_autoescape(["html"]),
                      undefined=ChainableUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters["num"] = _f
    # arithmetic in a template must never abort the document: a measurement that
    # is absent renders as a dash, exactly as `num` does
    env.filters["mul"] = lambda v, k: (_num_or_none(v) * k
                                       if _num_or_none(v) is not None else None)
    env.filters["sub"] = lambda v, k: (_num_or_none(v) - k
                                       if _num_or_none(v) is not None else None)
    env.filters["signed"] = lambda v, nd=1: (
        "—" if v is None or not np.isfinite(float(v)) else f"{float(v):+,.{nd}f}")
    return env.get_template(template).render(**ctx)


def write(R, cfg, out_dir: Path, narrative_path=None,
          template: str = DEFAULT_TEMPLATE,
          narrative_required: bool | None = None) -> Path:
    """Render and write, named by the allocated report identifier."""
    out_dir = Path(out_dir)
    html = render(R, cfg, out_dir, template, narrative_path,
                  narrative_required=narrative_required)
    rid = R.get("report_id")
    stem = rid.stem if rid is not None else "report"
    primary = out_dir / f"{stem}.html"
    primary.write_text(html, encoding="utf8")
    # a stable filename as well, so links in scripts and emails do not rot
    (out_dir / "report.html").write_text(html, encoding="utf8")
    if getattr(cfg.report, "pdf", True):
        pdf = to_pdf(primary, browser=getattr(cfg.report, "browser", None))
        if pdf is not None:
            import shutil, sys
            try:
                shutil.copyfile(pdf, out_dir / "report.pdf")
            except PermissionError:
                print("  report.pdf is open in another program and was not refreshed",
                      file=sys.stderr)
    return primary


# --------------------------------------------------------------------------
# PDF: the report's own print stylesheet, rendered by a headless browser
# --------------------------------------------------------------------------
_BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
)


def find_browser(explicit: str | None = None) -> str | None:
    """A Chromium-family browser to print with, or None."""
    import shutil
    if explicit:
        return explicit if Path(explicit).exists() else shutil.which(explicit)
    for c in _BROWSER_CANDIDATES:
        if Path(c).exists():
            return c
        w = shutil.which(c)
        if w:
            return w
    return None


def _place_pdf(tmp: Path, target: Path) -> Path:
    """Move the freshly printed file onto its name; if a viewer holds the old
    one open (Windows locks it), leave the new file beside it under the first
    free `.updated[-n].pdf` name and say so."""
    import os, sys
    candidates = [target] + [target.with_name(target.stem + (".updated.pdf" if n == 1 else f".updated-{n}.pdf"))
                             for n in range(1, 10)]
    for k, cand in enumerate(candidates):
        try:
            os.replace(tmp, cand)
        except PermissionError:
            continue
        if k:
            print(f"  {target.name} is open in another program and could not be replaced; "
                  f"the new PDF is {cand.name} - close the viewer and re-run to settle the name",
                  file=sys.stderr)
        return cand
    print(f"  could not place the PDF: {target.name} and its .updated variants are all "
          f"locked; the print is at {tmp.name}", file=sys.stderr)
    return tmp


def to_pdf(html_path: Path, pdf_path: Path | None = None, browser: str | None = None,
           timeout_s: int = 240) -> Path | None:
    """Print an HTML report to PDF with headless Chrome/Edge.

    Uses the template's @media print rules (Letter, page breaks per section), no
    browser header/footer. Returns the PDF path, or None if no browser was found
    or the print failed - a missing PDF must never fail the run. A stale PDF from
    an earlier run is removed first so a failure cannot masquerade as success;
    the browser's output is kept in `<stem>.pdf.log` beside it when it fails.
    """
    import subprocess, tempfile, shutil
    html_path = Path(html_path)
    pdf_path = Path(pdf_path) if pdf_path else html_path.with_suffix(".pdf")
    exe = find_browser(browser)
    if not exe:
        return None
    log = pdf_path.with_suffix(".pdf.log")
    tmp = pdf_path.with_name(pdf_path.stem + ".printing.pdf")
    # a private profile: printing must not depend on, or collide with, the
    # user's running browser session
    profile = tempfile.mkdtemp(prefix="magsurvey-print-")
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-first-run",
           "--no-default-browser-check", "--disable-extensions",
           f"--user-data-dir={profile}",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
           "--no-pdf-header-footer", f"--print-to-pdf={tmp}",
           html_path.resolve().as_uri()]
    try:
        r = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True,
                           errors="replace")
        ok = tmp.exists() and tmp.stat().st_size > 0
        if not ok:
            log.write_text("exit %s%s%s%s%s" % (r.returncode, chr(10), r.stdout, chr(10), r.stderr),
                           encoding="utf8")
            return None
        if log.exists():
            log.unlink()
        return _place_pdf(tmp, pdf_path)
    except Exception as exc:
        log.write_text(f"{type(exc).__name__}: {exc}", encoding="utf8")
        return None
    finally:
        shutil.rmtree(profile, ignore_errors=True)
