"""Turn a pipeline Result into the full deliverable set on disk."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import maps, exports, plates, basemap, report as _report
from .config import Config

# Half-equalised colour on the anomaly maps a client actually reads for targets.
# A residual is nearly all quiet ground carrying a regional ramp, with two or
# three compact anomalies an order of magnitude above it; on a straight linear
# stretch the ramp takes the colour range and the quiet ground reads as one flat
# tone. Rank equalisation fixes that, but taken all the way it darkens the high
# end until an anomaly sitting on the ramp stops standing out, so it is blended
# half and half with linear. See maps._equalised.
#
# Deliberately NOT applied to analytic_signal or residual_shallow: those are
# near-noise about zero over most of the block, and equalising them magnifies the
# noise into apparent structure and buries the anomalies. Linear is already the
# best rendering of a grid whose signal is two dots on a quiet field.
EQ = {"stretch": "equalised:0.5"}

# name -> (title, unit, colour job, extra kwargs)
PRODUCTS = {
    "tmi":              ("Total Magnetic Intensity", "nT", "diverging", {"contours": 14, **EQ}),
    "residual":         ("Residual magnetic anomaly", "nT", "diverging", {"contours": 14, **EQ}),
    "rtp":              ("Reduced to Pole (RTP)", "nT", "diverging", EQ),
    "rte":              ("Reduced to Equator (RTE)", "nT", "diverging", EQ),
    "1vd":              ("First vertical derivative", "nT/m", "diverging", {}),
    "2vd":              ("Second vertical derivative", "nT/m2", "diverging", {}),
    "thg":              ("Total horizontal gradient", "nT/m", "sequential", {}),
    "analytic_signal":  ("Analytic signal amplitude", "nT/m", "sequential", {}),
    "tilt":             ("Tilt derivative (TDR)", "degrees", "diverging", {"contours": 1}),
    "tdx":              ("Horizontal tilt (TDX)", "degrees", "sequential", {}),
    "theta":            ("Theta map", "degrees", "sequential", {}),
    "pseudogravity":    ("Pseudo-gravity", "arb.", "diverging", {}),
    "regional":         ("Regional field (deep sources)", "nT", "diverging", {}),
    "residual_shallow": ("Shallow residual (near-surface)", "nT", "diverging", {"contours": 12}),
    "susceptibility":   ("Apparent susceptibility", "SI", "sequential", {}),
    "spi":              ("Source Parameter Imaging depth", "m", "depth", {}),
}

BLURB = {
    "residual": "Diurnal, IGRF, platform and levelling corrections removed. This is the interpretation product.",
    "rtp": "Anomalies recentred over their sources; removes the dipolar skew from inclined field.",
    "analytic_signal": "Peaks over source edges independent of magnetisation direction - best hotspot locator.",
    "tilt": "Amplitude-normalised; the zero contour traces source edges, equally visible for weak and strong bodies.",
    "thg": "Maxima mark lateral contrasts - use with the tilt zero contour to map channel margins.",
    "1vd": "Sharpens shallow detail and suppresses regional gradient.",
    "susceptibility": "First-order magnetisation strength for an equivalent slab.",
    "spi": "Continuous depth-to-source image from the local wavenumber.",
    "residual_shallow": "Field remaining after removing what survives upward continuation - the near-surface component.",
    "regional": "Long-wavelength component from deeper or broader sources.",
}


def render_all(R, cfg: Config) -> dict:
    out = Path(cfg.output.dir)
    mp, gp, dp, sp = out / "maps", out / "grids", out / "data", out / "sections"
    written: dict[str, list[str]] = {"maps": [], "grids": [], "data": [], "sections": []}
    G, dpi = R["grids"], cfg.output.dpi
    outline, hot = R["outline"], R["hotspots"]
    acres = R["area_ha"] * 2.4710538
    sub_base = (f"{cfg.survey.name} | {R['area_ha']:.1f} ha ({acres:.1f} acres) | "
                f"{R['cell']:g} m cell | line spacing {R['spacing']:.1f} m | "
                f"datum {R['datum']:.0f} m AMSL")

    brand = (cfg.brand.company or None)

    # ---- imagery, fetched once and shared by every plate that wants it
    imagery = None
    if cfg.context.basemap:
        try:
            imagery = basemap.for_extent(G["residual"].extent, R["epsg"],
                                         cache=cfg.shared_cache_dir / "tiles",
                                         source=cfg.context.basemap_source,
                                         zoom=cfg.context.basemap_zoom)
        except Exception:
            imagery = None
    attribution = basemap.SOURCES.get(cfg.context.basemap_source,
                                      (None, ""))[1] if imagery else ""

    # ---- locator: nation, 25-mile radius, then the block
    legal = R.get("legal") or {}
    if cfg.context.basemap:
        try:
            from pyproj import Transformer
            pts = np.vstack([np.asarray(r, float) for r in outline])
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            lon0, lat0 = Transformer.from_crs(f"EPSG:{R['epsg']}", "EPSG:4326",
                                              always_xy=True).transform(cx, cy)
            rad = 25 * plates.MILE * 1.12
            regional = basemap.for_extent([cx - rad, cx + rad, cy - rad, cy + rad],
                                          R["epsg"], pad=0.0,
                                          cache=cfg.shared_cache_dir / "topo",
                                          source="esri_topo", target_px=1400)
            p = plates.plot_locator(lat0, lon0, outline, mp / "00a_locator.png",
                                    states=basemap.us_states(cfg.shared_cache_dir),
                                    regional=regional, block_imagery=imagery,
                                    legal=legal, site_name=cfg.survey.name,
                                    spacing_m=R["spacing"],
                                    attribution="Esri World Topographic Map / World Imagery",
                                    brand=brand, dpi=dpi)
            written["maps"].append(str(p))
        except Exception:
            pass

    # ---- location: where the block is, on the ground, in its section
    # the legal description already has its own box on this plate; repeating it in
    # the subtitle wraps the line and collides with the title
    loc_sub = (f"{cfg.survey.name} | {R['area_ha']:.1f} ha ({acres:.1f} acres) | "
               f"{R['spacing']:.1f} m line spacing | "
               f"{R['qc']['coverage']['line_km']:.1f} line-km")
    p = plates.plot_location(outline, R["points"], mp / "00_location_and_outline.png",
                             imagery=imagery, plss_ctx=R.get("plss"), legal=legal,
                             title="Survey location and outline", sub=loc_sub,
                             attribution=attribution, brand=brand, dpi=dpi)
    written["maps"].append(str(p))

    # ---- coverage and outline
    p = maps.plot_coverage(R["points"], outline, mp / "01_coverage_and_outline.png",
                           "Survey coverage and area outline",
                           f"{sub_base} | {R['qc']['coverage']['line_km']:.1f} line-km", dpi)
    written["maps"].append(str(p))

    # ---- flight path: order, direction, turns, and height along the way
    p = plates.plot_flight_path(R["points"], outline, mp / "02a_flight_path.png",
                                imagery=imagery, per_flight=R.get("per_flight"),
                                title="Flight path and platform behaviour",
                                sub=f"{cfg.survey.name} | "
                                    f"{R['points'].src.nunique()} flights | "
                                    f"{R['qc']['geometry']['n_lines']} lines at "
                                    f"{R['spacing']:.1f} m spacing | "
                                    f"{R['qc']['coverage']['line_km']:.1f} km flown",
                                attribution=attribution, brand=brand, dpi=dpi)
    written["maps"].append(str(p))

    # ---- acquisition and platform statistics
    p = plates.plot_flight_stats(R["points"], R["qc"], mp / "02b_acquisition_stats.png",
                                 brand=brand, dpi=dpi)
    written["maps"].append(str(p))

    # ---- QC sheet
    p = maps.plot_qc(R["points"], R["qc"]["base_station"], R["per_flight"],
                     mp / "02_acquisition_qc.png", dpi)
    written["maps"].append(str(p))

    # ---- main grid products
    for i, (key, (title, unit, kind, kw)) in enumerate(PRODUCTS.items(), start=3):
        if key not in G:
            continue
        cm = cfg.output.cmap if cfg.output.cmap in maps.CMAPS else None
        p = maps.plot_grid(G[key], mp / f"{i:02d}_{key}.png", title,
                           BLURB.get(key, sub_base), unit, kind,
                           cmap=cm if cm and kind != "depth" else kind,
                           outline=outline, dpi=dpi,
                           annotate=hot.head(12) if key in ("analytic_signal", "residual") else None,
                           center=np.nanmedian(G[key].z) if kind == "diverging" and key in
                           ("tmi", "spi", "susceptibility") else 0.0, **kw)
        written["maps"].append(str(p))

    # ---- upward continuation ladder
    uc = {k.replace("uc", "Upward continued ") + " m": v for k, v in G.items() if k.startswith("uc")}
    if uc:
        p = maps.plot_multi_uc({"Observed": G["residual"], **uc}, outline,
                               mp / "30_upward_continuation.png", dpi)
        written["maps"].append(str(p))

    # ---- Euler + spectrum
    if len(R["euler"]):
        p = maps.plot_euler(G["analytic_signal"], R["euler"], outline,
                            mp / "31_euler_depth_solutions.png",
                            "Euler deconvolution depth solutions",
                            f"{len(R['euler'])} accepted solutions over analytic signal", dpi)
        written["maps"].append(str(p))
    p = maps.plot_spectrum(R["spectrum"], mp / "32_radial_power_spectrum.png", dpi)
    written["maps"].append(str(p))

    # ---- cross-sections
    for i, pk in enumerate(R["sections"], 1):
        p = maps.plot_section(pk, sp / f"section_{i}.png", R["igrf"]["F"], dpi)
        written["sections"].append(str(p))

    # ---- products laid over the ground they were flown across
    if imagery is not None:
        for key, num, ttl, unit, kind, ct in (
                ("residual_shallow", "33", "Shallow residual over imagery", "nT", "diverging", 4),
                ("analytic_signal", "34", "Analytic signal over imagery", "nT/m", "sequential", None)):
            if key in G:
                p = plates.plot_on_imagery(
                    G[key], outline, mp / f"{num}_{key}_on_imagery.png", imagery,
                    ttl, sub_base, unit, kind, cfg.output.cmap if kind != "depth" else None,
                    attribution=attribution, brand=brand, contours=ct, dpi=dpi)
                written["maps"].append(str(p))

    # ---- next flights: the ground worth going back for, on the product that says why
    nf = R.get("next_flights") or []
    if nf:
        nfs = (f"{cfg.nextflights.spacing_m:g} m traverses, "
               f"{cfg.nextflights.tie_spacing_m:g} m ties, "
               f"{cfg.nextflights.height_m:g} m drape | "
               f"{sum(b['line_km'] for b in nf):.1f} line-km over "
               f"{sum(b['area_acres'] for b in nf):.0f} acres | "
               f"{sum(b['sorties'] or 0 for b in nf)} sorties at "
               f"{cfg.nextflights.speed_ms:g} m/s")
        p = plates.plot_next_flights(
            G.get("residual_shallow") or G["residual"], outline, nf,
            mp / "41_next_flights.png", imagery=imagery, hotspots=hot,
            title="Next flights: areas to investigate", sub=nfs,
            unit="nT", kind="diverging", cmap=cfg.output.cmap,
            attribution=attribution, brand=brand, dpi=dpi)
        written["maps"].append(str(p))

    # ---- channel: plan, long section, and sections across it
    ch = R.get("channel")
    if ch and len(ch.get("axis", [])):
        m = ch["metrics"]
        csub = (f"{m['length_m']:.0f} m long | sinuosity {m['sinuosity']:.2f} | "
                f"axis {m['azimuth']:.0f} deg | {R['spacing']:.1f} m line spacing")
        if m.get("width_p10_50_90"):
            csub += f" | median width {m['width_p10_50_90'][1]:.0f} m"
        p = plates.plot_channel_plan(
            G.get(cfg.channel.source) or G["residual"], ch["axis"], ch["stations"],
            ch.get("margins"), ch["sections"], outline, mp / "35_channel_axis.png",
            imagery=imagery, sub=csub, cmap=cfg.output.cmap, hotspots=hot,
            attribution=attribution, brand=brand, dpi=dpi)
        written["maps"].append(str(p))
        if ch.get("long"):
            p = plates.plot_channel_long(ch["long"], ch["stations"], m,
                                         sp / "channel_long_section.png",
                                         brand=brand, dpi=dpi)
            written["sections"].append(str(p))
        for j, pk in enumerate(ch["sections"]):
            p = maps.plot_section(pk, sp / f"channel_xs_{chr(65 + j)}.png",
                                  R["igrf"]["F"], dpi)
            written["sections"].append(str(p))
        # all sections on one sheet, shared scales, so they can be compared
        p = plates.plot_section_panel(
            ch["sections"], sp / "channel_sections_panel.png", agl=R.get("agl"),
            sub=f"{len(ch['sections'])} sections, {cfg.channel.section_spacing:.0f} m "
                f"apart, cut perpendicular to the local channel direction",
            brand=brand, dpi=dpi)
        if p:
            written["sections"].append(str(p))
        p = plates.plot_fence(
            ch["sections"], ch["axis"], outline, sp / "channel_fence.png",
            agl=R.get("agl"), hotspots=hot,
            sub=f"{m['length_m']:.0f} m of channel, sections at their true positions",
            brand=brand, dpi=dpi)
        if p:
            written["sections"].append(str(p))
        try:
            shift = float(((R.get("qc") or {}).get("terrain", {}).get("dem_bias") or {})
                          .get("dem_minus_log_median_m", 0.0) or 0.0)
            p = plates.plot_isometric(
                ch["sections"], ch["axis"], ch.get("stations"), sp / "channel_isometric.png",
                dem=R.get("dem"), dem_shift=shift, agl=R.get("agl"), outline=outline,
                sub=f"{m['length_m']:.0f} m of channel | {len(ch['sections'])} sections | "
                    f"ground from the elevation model, corrected {shift:+.1f} m by the rangefinder",
                brand=brand, dpi=dpi)
            if p:
                written["sections"].append(str(p))
        except Exception as exc:
            print(f"    ! isometric view skipped: {exc}")
        ch["axis"].to_csv(dp / "channel_axis.csv", index=False)
        written["data"].append(str(dp / "channel_axis.csv"))
        if len(ch["stations"]):
            ch["stations"].to_csv(dp / "channel_stations.csv", index=False)
            written["data"].append(str(dp / "channel_stations.csv"))

    # ---- near-surface depth slices
    ns = R.get("nearsurface") or {}
    if ns.get("available") and R.get("voxels") is not None and R.get("agl"):
        try:
            from . import tonnage as _tng
            prof = _tng.depth_profile(R["voxels"], agl=R["agl"])
            blk = ns["domains"][0]
            p = plates.plot_depth_slices(
                R["voxels"], R["agl"], cfg.nearsurface.slice_depths_m, outline,
                mp / "38_near_surface_slices.png",
                axis=(ch["axis"] if ch and len(ch.get("axis", [])) else None),
                hotspots=hot, max_depth=cfg.nearsurface.max_depth_m, profile=prof,
                sub=f"0-{cfg.nearsurface.max_depth_m:.0f} m below ground | "
                    f"{blk['n_layers_in_window']} model layers in the interval | "
                    f"clearance {R['agl']:.1f} m",
                brand=brand, dpi=dpi)
            if p:
                written["maps"].append(str(p))
        except Exception:
            pass
        # ---- the same interval as one large stand-alone map
        try:
            blk = ns["domains"][0]
            p = plates.plot_near_surface_map(
                R["voxels"], R["agl"], cfg.nearsurface.max_depth_m, outline,
                mp / "39_near_surface_map.png", imagery=imagery,
                axis=(ch["axis"] if ch and len(ch.get("axis", [])) else None),
                margins=(ch.get("margins") if ch else None), hotspots=hot,
                stats={"magnetite_tonnes": blk.get("magnetite_tonnes"),
                       "plan_area_acres": blk.get("plan_area_acres"),
                       "plan_area_ha": blk.get("plan_area_ha"),
                       "n_layers_in_window": blk.get("n_layers_in_window")},
                sub=f"{sub_base} | thickness-weighted mean of the inverted susceptibility "
                    f"over 0-{cfg.nearsurface.max_depth_m:.0f} m below ground",
                attribution=attribution, brand=brand, cmap=cfg.output.cmap, dpi=dpi)
            if p:
                written["maps"].append(str(p))
        except Exception as exc:
            print(f"    ! near-surface map skipped: {exc}")
        try:
            shift = float(((R.get("qc") or {}).get("terrain", {}).get("dem_bias") or {})
                          .get("dem_minus_log_median_m", 0.0) or 0.0)
            p = plates.plot_near_surface_iso(
                R["voxels"], R["agl"], cfg.nearsurface.max_depth_m, outline,
                mp / "40_near_surface_isometric.png", dem=R.get("dem"), dem_shift=shift,
                axis=(ch["axis"] if ch and len(ch.get("axis", [])) else None), hotspots=hot,
                sub=f"{sub_base} | ground from the elevation model, corrected {shift:+.1f} m by the rangefinder",
                brand=brand, cmap=cfg.output.cmap, dpi=dpi)
            if p:
                written["maps"].append(str(p))
        except Exception as exc:
            print(f"    ! near-surface isometric skipped: {exc}")

    # ---- terrain
    if R.get("dem") is not None:
        p = plates.plot_terrain(R["dem"], R["slope"], G.get("terrain_effect"),
                                R["qc"].get("terrain", {}), mp / "36_terrain.png",
                                outline=outline, brand=brand, dpi=dpi)
        written["maps"].append(str(p))

    # ---- space weather
    if R.get("space_weather", {}).get("available"):
        p = plates.plot_spaceweather(R["space_weather"], R["per_flight"],
                                     mp / "37_space_weather.png", brand=brand, dpi=dpi)
        if p:
            written["maps"].append(str(p))

    # ---- grid exports
    for key, gr in G.items():
        if cfg.output.write_geotiff:
            try:
                written["grids"].append(str(exports.to_geotiff(gr, gp / f"{key}.tif")))
            except Exception:
                pass
        if cfg.output.write_grd:
            written["grids"].append(str(exports.to_surfer_grd(gr, gp / f"{key}.grd")))

    # ---- vector / tabular exports
    written["data"].append(str(exports.points_to_csv(R["points"], dp / "processed_points.csv", R["epsg"])))
    written["data"].append(str(exports.hotspots_to_csv(hot, dp / "hotspots.csv", R["epsg"])))
    if len(R["euler"]):
        R["euler"].to_csv(dp / "euler_solutions.csv", index=False)
        written["data"].append(str(dp / "euler_solutions.csv"))
    R["per_flight"].to_csv(dp / "base_station_per_flight.csv", index=False)
    written["data"].append(str(dp / "base_station_per_flight.csv"))
    if cfg.output.write_kml:
        written["data"].append(str(exports.outline_to_kml(outline, R["epsg"],
                                                          dp / "survey_outline.kml",
                                                          f"{cfg.survey.name} outline", hot)))
    written["data"].append(str(exports.outline_to_geojson(outline, R["epsg"],
                                                          dp / "survey_outline.geojson")))
    (out / "qc_report.json").write_text(json.dumps(_clean(R["qc"]), indent=2, default=str))
    written["data"].append(str(out / "qc_report.json"))
    rid = R.get("report_id")
    if rid is not None:
        (out / "report_id.json").write_text(json.dumps(rid.to_dict(), indent=1))
        written["data"].append(str(out / "report_id.json"))

    # ---- the client-facing report, generated from this run
    if cfg.output.write_report:
        try:
            narr, required = cfg.report.narrative, True
            if narr is None:
                # discovered rather than configured: absence is normal
                cand = Path(cfg.survey.data_dir) / "narrative.md"
                narr, required = (str(cand) if cand.exists() else None), False
            p = _report.write(R, cfg, out, narrative_path=narr,
                              template=cfg.report.template,
                              narrative_required=required)
            written.setdefault("report", []).append(str(p))
        except Exception as exc:
            written.setdefault("report", []).append(f"FAILED: {exc}")

    # ---- GIS interchange layers (shapefile / KMZ / GeoJSON / colour GeoTIFF)
    if cfg.output.write_gis:
        from . import gis
        written.update(gis.write_gis_package(R, cfg, out))
    return written


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o
