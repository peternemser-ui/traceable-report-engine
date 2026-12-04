"""Survey configuration - everything a new survey needs to declare."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import datetime as _dt
import yaml


# keys whose values are paths, and so must be rebased when a config is inherited
# from a file in another directory
PATH_KEYS = {
    ("survey", "data_dir"), ("survey", "boundary"), ("output", "dir"), ("base", "csv_path"),
    ("terrain", "dem_path"), ("terrain", "flight_logs"),
    ("report", "registry"), ("report", "narrative"),
    ("mission", "boundary"), ("mission", "plan"),
}
MAX_EXTENDS_DEPTH = 8


def deep_merge(base: dict, over: dict) -> dict:
    """Recursive dict merge. Scalars and lists from `over` win outright."""
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _rebase(raw: dict, base_dir: Path) -> dict:
    """Make relative paths in an inherited file resolve against that file."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()}
    for section, key in PATH_KEYS:
        sec = out.get(section)
        if not isinstance(sec, dict):
            continue
        val = sec.get(key)
        if isinstance(val, str) and val and not Path(val).is_absolute():
            sec[key] = str((base_dir / val).resolve())
        elif isinstance(val, list):
            sec[key] = [str((base_dir / v).resolve())
                        if isinstance(v, str) and not Path(v).is_absolute() else v
                        for v in val]
    return out


def load_raw(path: str | Path, _depth: int = 0, _seen=None) -> dict:
    """Raw config dict with the `extends:` chain resolved, parents first."""
    p = Path(path).resolve()
    _seen = _seen or set()
    if p in _seen:
        raise ValueError(f"circular extends chain at {p}")
    if _depth > MAX_EXTENDS_DEPTH:
        raise ValueError(f"extends chain deeper than {MAX_EXTENDS_DEPTH} at {p}")
    _seen = _seen | {p}

    raw = yaml.safe_load(p.read_text(encoding="utf8")) or {}
    parent_ref = raw.pop("extends", None)
    raw = _rebase(raw, p.parent)
    if not parent_ref:
        return raw
    refs = parent_ref if isinstance(parent_ref, list) else [parent_ref]
    merged: dict = {}
    for ref in refs:
        rp = Path(ref)
        rp = rp if rp.is_absolute() else (p.parent / rp)
        merged = deep_merge(merged, load_raw(rp, _depth + 1, _seen))
    return deep_merge(merged, raw)


@dataclass
class SensorCfg:
    """Magnetometer / platform description."""
    sample_rate_hz: float = 200.0        # raw logging rate
    gain: float = 1.0                    # divide raw counts by this to get nT
    auto_gain: bool = True               # solve gain from |B| vs IGRF (catches sqrt(2) errors)
    columns: dict[str, str] = field(default_factory=lambda: {
        "time": "Time", "x": "magneticX/nT", "y": "magneticY/nT", "z": "magneticZ/nT",
        "total": "magneticTotal/nT", "lon": "longitude/", "lat": "latitude/",
        "alt": "altitude/m"})
    encoding: str = "latin-1"
    time_format: str = "%Y-%m-%d %H:%M:%S"
    null_time_prefix: str = "0000-00-00"  # rows with this timestamp are discarded
    # Where the Tolles-Lawson coefficients come from:
    #   manoeuvre - the un-timestamped figure-of-merit box (default; the textbook way)
    #   survey    - the survey lines themselves, band-passed so geology is excluded;
    #               use when the box was short or poorly flown and the raw data show a
    #               large heading effect (reciprocal lines disagree by tens of nT)
    #   auto      - manoeuvre, unless its improvement ratio is below
    #               compensation_min_ratio, then survey
    compensation_fit: str = "manoeuvre"
    compensation_band: list = field(default_factory=lambda: [0.2, 10.0])  # Hz, survey fit
    compensation_min_ratio: float = 2.0
    # Survey-fit Tolles-Lawson per airframe. A block mosaicked from campaigns flown
    # on different aircraft has a different platform field under each sensor, and one
    # set of 16 coefficients cannot describe both. {group name: regex on the source
    # file name}; files matching none of the patterns form one further group. Empty
    # (the default) fits one set across the whole survey, as before.
    compensation_groups: dict = field(default_factory=dict)


@dataclass
class SurveyCfg:
    name: str = "survey"
    data_dir: str = "."
    glob: str = "*.csv"
    epsg: int | None = None              # projected CRS; None -> auto UTM
    epoch: str | None = None             # YYYY-MM-DD for IGRF; None -> from data
    time_is_utc: bool = True             # False -> apply utc_offset_hours
    utc_offset_hours: float = 0.0
    min_speed_ms: float = 1.5            # below this the platform is stationary
    line_break_deg: float = 30.0         # heading change that ends a survey line
    min_line_samples: int = 15
    # Nominal traverse spacing, in metres. Normally measured from the data. Declare
    # it where the measurement cannot work: a block flown as adjacent segments with
    # different traverse azimuths interleaves two grids, and the across-strike
    # centroid spacing of the union is not the spacing of either. Both the estimate
    # and the declared value are reported.
    line_spacing_m: float | None = None
    # The ground the client is paying to have covered - a lease, a claim, a permit
    # area - as KML, KMZ or GeoJSON. Used only to report coverage against it. It is
    # NOT mission.boundary: that names the polygon one plan is graded against, which
    # for a block flown in chunks is one chunk's share. Where a survey covers part of
    # a lease, this is the file that makes "58.7 per cent" a computed number rather
    # than a sentence someone remembered to write.
    boundary: str | None = None


@dataclass
class BaseCfg:
    """Diurnal base station."""
    source: str = "usgs"                 # usgs | csv | none
    observatory: str = "BOU"
    sampling_period: int = 1             # seconds
    data_type: str = "variation"
    csv_path: str | None = None
    max_distance_km: float = 300.0       # QC warning threshold
    # Multi-observatory estimate of the diurnal at the site. The nearest `stations`
    # observatories within `max_station_km` are fetched; each record is split into a
    # slow part (the solar-quiet daily curve, which travels with local time) and a
    # fast part (disturbance, which is simultaneous in UT), and the site value is the
    # inverse-distance-weighted sum of the slow parts shifted to the site's local
    # time plus the fast parts as recorded. Validated by predicting the nearest
    # observatory from the others. method: multi | nearest
    method: str = "multi"
    stations: int = 5
    max_station_km: float = 1500.0
    idw_power: float = 2.0
    slow_hours: float = 3.0


@dataclass
class GridCfg:
    cell_size: float | None = None       # metres; None -> line_spacing/4
    blank_distance: float | None = None  # None -> 1.0 * line_spacing
    tension: float = 0.35                # 0 = pure min-curvature, ->1 = stiffer
    datum_mode: str = "equivalent_source"  # equivalent_source | as_flown
    datum_height: float | None = None     # m AMSL; None -> mean flight altitude


@dataclass
class LevelCfg:
    """Levelling. Tie lines are used when flown, statistics only when they are not."""
    method: str = "auto"          # auto | tie | statistical
    tie_ids: list | None = None   # explicit tie line ids; None -> detect by azimuth
    tie_tol_deg: float = 30.0     # how far off the traverse azimuth counts as a tie
    order: int = 1                # correction along a traverse: 1 = offset + drift
    tie_order: int = 0            # ties are short and flown fast: offset only
    damp: float = 1e-2
    max_gap_m: float = 25.0       # a crossing needs a sample this close on both lines
    min_crossings: int = 3        # below this a "tie" is a turn or a transit
    min_coverage: float = 0.7
    # How far across the block a crosswise line must reach before it is believed as
    # a tie. 0.6 suits a block flown as one grid. A block flown as adjacent segments
    # with a tie network in each has ties that only span their own segment; lower it
    # to just under that fraction and read qc.tie_lines.evidence to check what got in.
    tie_min_span_frac: float = 0.6
    # How many distinct tie headings to accept. One is right for a block flown as a
    # single grid. A block flown as adjacent segments carries one tie network per
    # segment, on its own heading; with 1 the largest is taken and the rest are
    # called transits, which levels one segment and abandons the other.
    tie_groups: int = 1
    # What to do with lines that are neither traverses nor accepted ties (ferry legs,
    # departure/return-to-home, turn fragments):
    #   reject_inconsistent - keep them unless they sit off the traverses they cross
    #   reject_all          - grid the designed survey only: traverses plus ties
    transit_policy: str = "reject_inconsistent"
    # Traverses that cross no tie get no network correction. With orphan_policy
    # 'neighbour' they are shifted onto the levelled lines within orphan_radius_m
    # (default 1.5 x line spacing); 'none' leaves them as flown. Lines that even
    # then have no levelled neighbour follow orphan_fallback: 'keep' or 'drop'.
    orphan_policy: str = "neighbour"
    orphan_radius_m: float | None = None
    orphan_min_pairs: int = 8
    orphan_fallback: str = "keep"
    orphan_max_scatter_nT: float | None = None   # drop an orphan that still scatters more than this against its neighbours
    # Named lines to drop outright, after levelling and before gridding. For legs
    # that are demonstrably not survey but survive every automatic gate - the
    # classic case being a climb-out or transit that is the ONLY line in its
    # corner of the block, so it defines its own local drape, crosses no tie, and
    # has no levelled neighbour to be shifted onto. Alone, it is unfalsifiable to
    # every test the pipeline runs, and the gridder will then extrapolate it into
    # the blank margin beyond it. `transit_policy: reject_all` also catches these
    # but takes every off-azimuth leg with them, including the ones carrying real
    # coverage. Ids are the line numbers of THIS run: re-derive them from
    # qc_report.json whenever anything upstream of line assignment changes.
    exclude_lines: list | None = None
    # Level a mosaic block by block: {block name: regex on the source file name}.
    # Each block is levelled alone (flight shifts, its own ties or statistics), then
    # every further block is joined to the ones before it by one constant shift
    # measured on the overlap. Empty (the default) levels the survey as one block.
    block_groups: dict = field(default_factory=dict)
    # Per block in block_groups: "auto" (ties, else statistical) or "flight" (sortie
    # offsets only). Blocks not named use "auto".
    block_methods: dict = field(default_factory=dict)
    # Blocks (names from block_groups) to join sortie by sortie instead of as one
    # unit - for a day whose sorties do not agree with each other. Units are joined
    # greedily, each to the most-overlapping part of what is already joined.
    split_sorties: list = field(default_factory=list)


@dataclass
class FlightStateCfg:
    """What the aircraft was doing when each sample was taken.

    The magnetometer records from power-up to shutdown, but only the survey lines
    are a survey. Climb-outs, turns, ferry legs and the return-to-home are flown at
    a different height and a different attitude, and gridding them puts the
    platform into the map. See flightstate.py for the three tests and what each
    policy does with the result.
    """
    enabled: bool = True
    # flag - classify and report only
    # exclude - drop everything that is not survey state
    # compensate - drop the manoeuvring samples and the ferry/return legs, and
    #              reduce the rest onto the drape with the measured dF/dh
    policy: str = "compensate"
    max_climb_ms: float = 1.5         # measured over a smoothed window, not fix to fix;
                                      # a 20% slope at 4 m/s is a legitimate 0.8 m/s
    max_turn_rate_dps: float = 12.0   # heading change per second
    max_tilt_deg: float = 12.0        # beyond the attitude range T-L was fitted on
    drape_radius_m: float | None = None   # None -> 1.5 x line spacing
    max_drape_dev_m: float = 6.0      # off the local drape surface by more than this
    max_compensate_m: float = 15.0    # beyond this dF/dh is not honest; drop instead
    min_drape_slope: float = 0.35     # d(alt)/d(drape ref) along a line: ~1 drape, ~0 ferry
    min_drape_relief_m: float = 6.0   # only test the slope where the ground moves
    min_line_samples: int = 10
    # Keep only fixes whose MEASURED clearance (terrain.flight_logs) lies inside
    # [lo, hi] metres, applied after the state policy and before levelling, so every
    # grid is built from one sensor height. None (the default) keeps every height.
    # Fixes with no logged clearance are dropped ("drop") or kept ("keep").
    agl_band_m: list | None = None
    agl_band_missing: str = "drop"


@dataclass
class InterpCfg:
    structural_index: list[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0])
    euler_window: int = 10               # grid cells
    euler_max_depth_error: float = 0.15  # keep solutions with sigma/z below this
    upward_continue: list[float] = field(default_factory=lambda: [5.0, 10.0, 20.0, 40.0])
    regional_height: float = 40.0        # UC height used for regional/residual split
    susceptibility_thickness: float = 10.0  # m, for apparent-susceptibility slab
    inversion_depths: list[float] = field(default_factory=lambda: [2, 5, 10, 20, 35, 60])
    # Depths below GROUND, converted using measured clearance. Preferred whenever
    # clearance is known: layers specified below the flight datum can land above
    # the ground surface, where they model air and waste the inversion's freedom.
    inversion_depths_below_ground: list[float] | None = None
    inversion_damping: float = 1e-2
    hotspot_percentile: float = 97.0
    # Ground truth the automatic cultural scan cannot see (it has a 60 nT floor):
    # {"H01": "survey truck at the launch site", "H03": "steel stock-water tank"}.
    # Applied to the picks after the scan, so every table and map carries it.
    known_cultural: dict[str, str] = field(default_factory=dict)
    profiles: list[dict[str, Any]] = field(default_factory=list)  # cross-sections


@dataclass
class ChannelCfg:
    """Tracing a channel / streak and measuring it along its length."""
    enabled: bool = True
    source: str = "residual_shallow"      # grid the ridge is traced on
    reduce_to_pole: bool = True           # recentre anomalies over their sources first
    station_spacing: float = 10.0         # m between measurement stations
    bend_penalty: float = 0.45            # higher = straighter axis
    smooth_m: float = 8.0
    half_width: float = 90.0              # transverse search half-width
    section_spacing: float = 120.0        # m between cross-sections
    section_half_length: float = 110.0
    max_sections: int = 6
    azimuth: float | None = None          # None -> from the anomaly's own elongation
    voxel_fraction: float = 0.5           # fraction of column peak counted as fill


@dataclass
class TerrainCfg:
    """Ground surface: clearance, slope, and the topography's own magnetic effect."""
    enabled: bool = True
    dem_path: str | None = None           # None -> fetch public elevation tiles
    flight_logs: str | list | None = None  # ArduPilot .bin glob; authoritative AGL
    rangefinder_max_m: float | None = None  # drop saturated readings above this
    cell: float | None = None             # None -> grid cell size
    susceptibility: float = 0.002         # assumed bulk susceptibility of country rock
    solve_scale: bool = True              # least-squares fit the amplitude actually present
    apply_correction: bool = False        # report by default; subtract only on request
    parker_terms: int = 4


@dataclass
class NearSurfaceCfg:
    """A shallow interval reported separately, for near-surface extraction.

    Mining the first few metres is a different question from finding a body at
    depth: what matters is how much sits above a depth a machine can reach, and
    what has to be stripped to get at it.
    """
    enabled: bool = False
    max_depth_m: float = 10.0             # base of the near-surface interval
    slice_depths_m: list = field(default_factory=lambda: [2.0, 4.0, 6.0, 8.0, 10.0])
    target_top_m: float | None = None     # known stratigraphy, if any
    target_base_m: float | None = None
    target_thickness_m: float | None = None
    target_description: str = ""
    overburden_m: float | None = None     # material above the target


@dataclass
class TonnageCfg:
    """Magnetite volume and tonnage from the inverted susceptibility model.

    Off by default: it is only meaningful with a 3-D inversion, and the numbers
    must never appear without the exploration-target wording that travels with
    them. See tonnage.py for what magnetics can and cannot constrain.
    """
    enabled: bool = False
    host_density: float = 2.05            # t/m3, in-situ bulk of the host
    host_density_range: tuple = (1.85, 2.35)
    clark_coeff: float = 3.1              # k(SI) per unit magnetite volume fraction
    cutoff_si: float = 0.0005             # what counts as mineralised material
    depth_uncertainty_pct: float = 35.0
    susceptibility_uncertainty_pct: float = 40.0
    area_uncertainty_pct: float = 15.0
    n_draws: int = 20000


@dataclass
class ContextCfg:
    """External context: imagery, cadastral grid, planetary space weather.

    `shared_cache` holds only PUBLIC reference data - map tiles, elevation tiles,
    observatory records, cadastral polygons. No survey measurement ever enters it,
    so two clients cannot see each other through the cache. Survey-specific
    intermediates stay under that survey's own output directory.
    """
    shared_cache: str | None = None       # None -> ~/.magsurvey/cache
    basemap: bool = True
    basemap_source: str = "esri_imagery"
    basemap_zoom: int | None = None
    plss: bool = True
    space_weather: bool = True


@dataclass
class BrandCfg:
    """Who the report is from - stamped on plates and the report header."""
    company: str = ""
    address: str = ""
    client: str = ""
    project: str = ""


@dataclass
class ReportCfg:
    """Report identity. The number is allocated from the registry, never typed."""
    issuer: str = "AUPT"                  # house code; AuPt issues every report
    registry: str = "registry.json"       # shared across every survey and client
    client: str = ""                      # recipient
    project: str = ""
    block: str = ""                       # defaults to survey.name
    title: str = ""
    narrative: str | None = None          # markdown sidecar with the authored prose
    template: str = "report.html.j2"      # override to use a custom template
    full_content_hash: bool = False       # hash file bytes, not just name+size
    pdf: bool = True                      # also print the report to PDF (headless Chrome/Edge)
    browser: str | None = None            # path to chrome/msedge; None -> search the usual places
    # Optional block-specific plates, drawn outside the pipeline and dropped into
    # maps/90_custom1.png and maps/91_custom2.png before `report` runs. Absent file
    # or empty title -> the figure is not rendered and nothing else changes.
    captions: dict[str, str] = field(default_factory=dict)


@dataclass
class OutputCfg:
    dir: str = "output"
    dpi: int = 200
    cmap: str = "magsurvey"
    write_geotiff: bool = True
    write_kml: bool = True
    write_grd: bool = True
    write_gis: bool = True          # shapefiles, KMZ, GeoJSON, colour GeoTIFFs
    write_report: bool = True
    # A trial run: process and write products, but do not consume a revision
    # letter in the report registry. Set by `magsurvey run --trial`, for
    # comparing processing options without issuing three reports to get one.
    trial: bool = False


@dataclass
class MissionCfg:
    """What the block is meant to fly, and what to grade the plan against.

    The plan is reviewed before the survey exists, so these live alongside the
    survey config rather than inside it: `magsurvey plan-review` reads them and
    a block inherits the aircraft's endurance from the house profile without
    restating it. `boundary` is the ground the client is paying to have covered,
    and is the only thing a plan cannot be checked against from inside itself.
    """
    plan: str | None = None            # the .plan under missions/
    boundary: str | None = None        # lease or claim polygon: kml, kmz, geojson
    speed_ms: float | None = None      # survey speed; None -> the plan's own
    endurance_min: float = 25.0        # usable flight minutes per battery
    target_depth_m: float | None = None
    min_coverage_pct: float = 95.0


@dataclass
class NextFlightsCfg:
    """Ground worth going back for, and the geometry to fly it at.

    A finished survey usually leaves a short list of questions it cannot answer
    at the spacing it was flown. Declaring them here rather than in prose means
    the report can draw them on the map, cost them in line-km and sorties from
    the same speed and endurance figures the plan review uses, and carry them
    forward to the next block unchanged.

    Each entry in `blocks` is:
        id       short label drawn on the plate, e.g. NF1
        name     what it is for, one line
        centre   [easting, northing] in the survey's own EPSG
        size_m   [along_strike, across_strike] extent of the rectangle
        azimuth  bearing the rectangle's long axis points, degrees
        line_az  traverse bearing; None -> across the long axis (azimuth + 90)
        why      the question this block answers, one sentence, quoted in the report
    Per-block `spacing_m`, `tie_spacing_m` and `height_m` override the defaults.
    """
    enabled: bool = False
    height_m: float = 10.0            # drape clearance for the return visit
    spacing_m: float = 20.0           # traverse spacing
    tie_spacing_m: float = 50.0       # tie spacing
    speed_ms: float = 4.0
    endurance_min: float = 15.0       # usable minutes per battery, as flown
    turn_overhead: float = 1.25       # line-km flown per line-km surveyed, turns included
    blocks: list = field(default_factory=list)


@dataclass
class Config:
    survey: SurveyCfg = field(default_factory=SurveyCfg)
    sensor: SensorCfg = field(default_factory=SensorCfg)
    base: BaseCfg = field(default_factory=BaseCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    level: LevelCfg = field(default_factory=LevelCfg)
    flightstate: FlightStateCfg = field(default_factory=FlightStateCfg)
    interp: InterpCfg = field(default_factory=InterpCfg)
    channel: ChannelCfg = field(default_factory=ChannelCfg)
    report: ReportCfg = field(default_factory=ReportCfg)
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
    tonnage: TonnageCfg = field(default_factory=TonnageCfg)
    nearsurface: NearSurfaceCfg = field(default_factory=NearSurfaceCfg)
    context: ContextCfg = field(default_factory=ContextCfg)
    brand: BrandCfg = field(default_factory=BrandCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    mission: MissionCfg = field(default_factory=MissionCfg)
    nextflights: NextFlightsCfg = field(default_factory=NextFlightsCfg)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load a config, following any `extends:` chain first.

        A survey file inherits from its project, which inherits from the client,
        which inherits from the house profile - so a new block is a handful of
        lines rather than a copy of every sensor column and threshold. Paths in
        `extends` are relative to the file that declares them.

        Relative paths inside an inherited file resolve against that file's own
        directory, so a client profile can point at a shared narrative or logo
        without every survey needing to know where the client profile lives.
        """
        return cls.from_dict(load_raw(path))

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        return cls.load(path)

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        sub = {"survey": SurveyCfg, "sensor": SensorCfg, "base": BaseCfg,
               "grid": GridCfg, "level": LevelCfg,
               "flightstate": FlightStateCfg, "interp": InterpCfg,
               "channel": ChannelCfg,
               "terrain": TerrainCfg, "tonnage": TonnageCfg,
               "nearsurface": NearSurfaceCfg,
               "context": ContextCfg, "brand": BrandCfg,
               "report": ReportCfg, "mission": MissionCfg,
               "nextflights": NextFlightsCfg,
               "output": OutputCfg}
        kw = {}
        for k, klass in sub.items():
            kw[k] = klass(**(raw.get(k) or {}))
        return cls(**kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def shared_cache_dir(self) -> Path:
        d = self.context.shared_cache
        return Path(d).expanduser() if d else Path.home() / ".magsurvey" / "cache"

    @property
    def epoch_date(self) -> _dt.datetime | None:
        if self.survey.epoch:
            return _dt.datetime.strptime(self.survey.epoch, "%Y-%m-%d")
        return None
