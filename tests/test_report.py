"""Report generation and config inheritance.

Two properties matter more than anything else here, because both fail silently:

  * a report must never invent a number. Where a measurement is absent the
    document says so; it does not fall back to a plausible default.
  * a survey that skips a stage must still produce a complete report. Enterprise
    use means quick runs, surveys with no logs, and surveys with no inversion.
"""
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from traceport.config import Config, deep_merge, load_raw
from traceport import naming as nm
from traceport import report as rpt


# ------------------------------------------------------------------ inheritance
def write(p: Path, data: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data), encoding="utf8")
    return p


def test_deep_merge_recurses_and_child_wins():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    over = {"a": {"y": 20, "z": 30}, "c": 4}
    assert deep_merge(base, over) == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3, "c": 4}


def test_three_level_inheritance_merges_in_order(tmp_path):
    write(tmp_path / "house.yaml", {"brand": {"company": "House"},
                                    "base": {"observatory": "BOU", "sampling_period": 1},
                                    "grid": {"tension": 0.35}})
    write(tmp_path / "client" / "client.yaml",
          {"extends": "../house.yaml", "report": {"client": "Acme"}})
    write(tmp_path / "client" / "block" / "survey.yaml",
          {"extends": "../client.yaml", "survey": {"name": "Block A"},
           "grid": {"tension": 0.5}})

    cfg = Config.load(tmp_path / "client" / "block" / "survey.yaml")
    assert cfg.brand.company == "House"          # from the house profile
    assert cfg.report.client == "Acme"           # from the client
    assert cfg.survey.name == "Block A"          # from the survey
    assert cfg.grid.tension == 0.5               # survey overrides the house
    assert cfg.base.observatory == "BOU"         # inherited untouched


def test_relative_paths_resolve_against_the_file_that_declares_them(tmp_path):
    """A registry named in the house profile must not move when a block runs."""
    write(tmp_path / "house.yaml", {"report": {"registry": "registry.json"}})
    write(tmp_path / "a" / "b" / "survey.yaml", {"extends": "../../house.yaml"})
    cfg = Config.load(tmp_path / "a" / "b" / "survey.yaml")
    assert Path(cfg.report.registry) == (tmp_path / "registry.json").resolve()


def test_a_survey_can_override_an_inherited_path(tmp_path):
    write(tmp_path / "house.yaml", {"output": {"dir": "shared-output"}})
    write(tmp_path / "s" / "survey.yaml",
          {"extends": "../house.yaml", "output": {"dir": "runs/latest"}})
    cfg = Config.load(tmp_path / "s" / "survey.yaml")
    assert Path(cfg.output.dir) == (tmp_path / "s" / "runs" / "latest").resolve()


def test_circular_extends_is_reported_not_hung(tmp_path):
    write(tmp_path / "a.yaml", {"extends": "b.yaml"})
    write(tmp_path / "b.yaml", {"extends": "a.yaml"})
    with pytest.raises(ValueError, match="circular"):
        load_raw(tmp_path / "a.yaml")


def test_config_with_no_extends_still_loads(tmp_path):
    write(tmp_path / "plain.yaml", {"survey": {"name": "Solo"}})
    assert Config.load(tmp_path / "plain.yaml").survey.name == "Solo"


# ------------------------------------------------------- fingerprint stability
def test_moving_the_tree_does_not_create_a_new_revision():
    a = {"survey": {"name": "x", "data_dir": "/one/place", "min_speed_ms": 1.5},
         "grid": {"cell_size": 3.0}, "output": {"dir": "/out"},
         "brand": {"company": "A"}, "report": {"client": "A"}}
    b = {"survey": {"name": "x", "data_dir": "/somewhere/else", "min_speed_ms": 1.5},
         "grid": {"cell_size": 3.0}, "output": {"dir": "/elsewhere"},
         "brand": {"company": "B"}, "report": {"client": "B"}}
    assert (nm.config_fingerprint(nm.processing_keys(a))
            == nm.config_fingerprint(nm.processing_keys(b)))


def test_changing_a_processing_parameter_does_create_a_new_revision():
    a = {"grid": {"cell_size": 3.0}}
    b = {"grid": {"cell_size": 5.0}}
    assert (nm.config_fingerprint(nm.processing_keys(a))
            != nm.config_fingerprint(nm.processing_keys(b)))


def test_package_version_is_part_of_the_fingerprint():
    cfg = {"grid": {"cell_size": 3.0}}
    assert nm.config_fingerprint(cfg, "0.1.0") != nm.config_fingerprint(cfg, "0.2.0")


# ------------------------------------------------------------------ narrative
def test_narrative_splits_on_slot_headings(tmp_path):
    p = tmp_path / "narrative.md"
    p.write_text(textwrap.dedent("""
        # Title, ignored

        ## headline
        A channel runs the length of the block

        ## interpretation
        The target was a **channel**.

        Second paragraph.

        ## not_a_real_slot
        should be dropped
        """), encoding="utf8")
    n = rpt.load_narrative(p)
    assert set(n) == {"headline", "interpretation"}
    assert "channel runs" in n["headline"]
    assert "<strong>channel</strong>" in n["interpretation"]
    assert "<p>" in n["interpretation"], "markdown should become HTML"


def test_missing_narrative_is_empty_not_an_error(tmp_path):
    assert rpt.load_narrative(tmp_path / "nope.md") == {}
    assert rpt.load_narrative(None) == {}


# ------------------------------------------------------------------ formatting
@pytest.mark.parametrize("value,expected", [
    (1234.5, "1,234.5"), (0, "0.0"), (-2.25, "-2.2"),
    (None, "—"), (float("nan"), "—"), (float("inf"), "—"), ("abc", "—")])
def test_number_filter_never_invents_a_value(value, expected):
    """A missing measurement must read as a dash, never as zero."""
    assert rpt._f(value, 1) == expected


def test_long_date_avoids_the_platform_specific_day_format():
    """%-d is glibc-only and raises on Windows; this must work everywhere."""
    assert rpt._long_date("2026-08-07") == "7 August 2026"


# ------------------------------------------------------------------ figures
def test_only_figures_that_exist_are_packed(tmp_path):
    from PIL import Image
    (tmp_path / "maps").mkdir(parents=True)
    Image.new("RGB", (40, 30), "white").save(tmp_path / "maps" / "04_residual.png")
    packed = rpt.pack_figures(tmp_path)
    assert set(packed) == {"residual"}
    assert packed["residual"]["data"].startswith("data:image/jpeg;base64,")
    assert packed["residual"]["alt"]


def test_packing_an_empty_output_directory_yields_nothing(tmp_path):
    assert rpt.pack_figures(tmp_path) == {}


# ------------------------------------------------------------------ rendering
class FakeCfg:
    class survey:
        name = "Test Block"
        data_dir = "."
    class brand:
        company = "AuPt Industries LLC"
        address = "1 Example Street"
        client = ""
        project = ""
    class report:
        client = "Acme Minerals"
        project = "Testing"
        narrative = None
        template = "report.html.j2"


def minimal_result(**over):
    R = {
        "qc": {
            "ingest": {"rows_raw": 1000, "rows_survey": 900,
                       "rows_null_time": 50, "rows_no_gps_fix": 50},
            "geometry": {"n_lines": 20, "line_spacing_m": 13.2,
                         "along_line_m": 5.0, "speed_ms": 5.0},
            "coverage": {"area_ha": 25.0, "line_km": 17.0, "cell_size_m": 3.0},
            "stacking": {"per_sample_noise_nT": 2.7, "stacked_noise_nT": 0.19,
                         "stack_size": 200},
            "crossover_before": {"rms_nT": 36.8},
            "crossover_after": {"rms_nT": 12.8},
            "crossover_datum": {"rms_nT": 1.31},
            "microleveling": {"rms_removed_nT": 1.27},
            "base_station": {"observatory": "BOU", "distance_km": 244.0,
                             "coverage_pct": 100.0, "activity": "quiet",
                             "flight_days": ["2026-08-07"], "total_range_nT": 47.2},
        },
        "epsg": 32613, "datum_m": 1917.4, "datum": 1917.4,
        "spacing": 13.2, "area_ha": 25.0, "agl": 9.2,
        "hotspots": pd.DataFrame(), "per_flight": pd.DataFrame(),
        "legal": {}, "report_id": None,
    }
    R.update(over)
    return R


def test_a_bare_run_still_renders_a_complete_report(tmp_path):
    """No channel, no inversion, no logs, no imagery - it must still produce."""
    html = rpt.render(minimal_result(), FakeCfg, tmp_path)
    assert "<title>" in html and "</section>" in html
    assert "{{" not in html and "{%" not in html
    assert "Summary of findings" in html
    # sections with no data must be absent, not empty
    assert "Metallic and man-made object scan" not in html
    assert "Space weather verification" not in html


def test_an_unauthored_interpretation_says_so_rather_than_inventing_one(tmp_path):
    html = rpt.render(minimal_result(), FakeCfg, tmp_path)
    assert "Interpretation not yet authored" in html


def test_an_authored_interpretation_replaces_the_placeholder(tmp_path):
    p = tmp_path / "n.md"
    p.write_text("## interpretation\nThis is a buried channel.\n", encoding="utf8")
    html = rpt.render(minimal_result(), FakeCfg, tmp_path, narrative_path=p)
    assert "This is a buried channel." in html
    assert "Interpretation not yet authored" not in html


def test_optional_sections_appear_when_their_data_does(tmp_path):
    R = minimal_result()
    R["qc"]["cultural"] = {"n": 7, "n_cultural": 0, "by_class": {"geological": 7},
                           "amplitude_floor_nT": 60.0, "max_anomaly_nT": 34.9}
    R["qc"]["space_weather"] = {"available": True, "source": "NOAA SWPC",
                                "kp_max_flight": 1.67, "kp_max_day": 5.33,
                                "label": "quiet", "verdict": "survey grade",
                                "g_scale": "", "storm": False, "per_flight": [],
                                "alerts": []}
    html = rpt.render(R, FakeCfg, tmp_path)
    assert "Metallic and man-made object scan" in html
    assert "Space weather verification" in html
    assert "34.9" in html


def test_section_numbers_are_contiguous_however_many_sections_render(tmp_path):
    html = rpt.render(minimal_result(), FakeCfg, tmp_path)
    nums = [int(n) for n in re.findall(r'<span class="n">(\d+)</span>', html)]
    assert nums == list(range(1, len(nums) + 1)), "TOC numbering has a gap"


def test_the_report_never_shows_a_missing_number_as_zero(tmp_path):
    """The failure that would matter most: a dash must not become 0.0."""
    R = minimal_result()
    R["qc"]["geometry"]["speed_ms"] = None
    html = rpt.render(R, FakeCfg, tmp_path)
    assert "0.0 m/s" not in html


def test_client_name_reaches_the_cover(tmp_path):
    html = rpt.render(minimal_result(), FakeCfg, tmp_path)
    assert "Acme Minerals" in html
    assert "AuPt Industries LLC" in html


def test_write_names_the_file_after_the_report_id(tmp_path):
    rid = nm.ReportId("AUPT-2026-0007", "B", "test-block", "2026-08-09")
    p = rpt.write(minimal_result(report_id=rid), FakeCfg, tmp_path)
    assert p.name == "AUPT-2026-0007_RevB_test-block.html"
    assert (tmp_path / "report.html").exists(), "stable filename should also exist"
    assert p.read_text(encoding="utf8") == (tmp_path / "report.html").read_text(encoding="utf8")


def test_a_configured_narrative_that_is_missing_fails_loudly(tmp_path):
    """The silent version of this ships a report that looks finished but is not."""
    with pytest.raises(FileNotFoundError, match="narrative configured but not found"):
        rpt.load_narrative(tmp_path / "typo.md", required=True)


def test_a_discovered_narrative_that_is_absent_is_fine(tmp_path):
    assert rpt.load_narrative(tmp_path / "none.md", required=False) == {}


def test_render_propagates_a_missing_configured_narrative(tmp_path):
    with pytest.raises(FileNotFoundError):
        rpt.render(minimal_result(), FakeCfg, tmp_path,
                   narrative_path=tmp_path / "gone.md")


# test_tonnage_section_carries_its_reporting_status lives with the Monte Carlo
# module it exercises, in the target-interval-calibration repository.
