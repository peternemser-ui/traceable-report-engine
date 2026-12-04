"""Report identifier allocation.

A report number is only worth having if it is stable. These tests pin the two
behaviours that make it stable - idempotent re-rendering, and the split between a
new revision and a new number - because both are easy to break and neither shows
up until a client is holding two documents with the same number.
"""
import json
import datetime as dt
import numpy as np
import pytest

from traceport import naming as nm


def reg(tmp_path):
    return tmp_path / "registry.json"


def alloc(path, data_fp="d1", config_fp="c1", block="example-north", year=2026, **kw):
    return nm.allocate(path, client="Example Operator", project="example", block=block,
                       data_fp=data_fp, config_fp=config_fp, year=year,
                       issued="2026-08-08", **kw)


# ------------------------------------------------------------------ format
def test_number_format_is_issuer_year_sequence():
    r = nm.ReportId("AUPT-2026-0014", "B", "example-north", "2026-08-08")
    assert r.full == "AUPT-2026-0014 Rev B"
    assert r.stem == "AUPT-2026-0014_RevB_example-north"
    assert " " not in r.stem and "/" not in r.stem


@pytest.mark.parametrize("n,letter", [(0, "A"), (1, "B"), (25, "Z"), (26, "AA"), (27, "AB")])
def test_revision_letters_follow_spreadsheet_order(n, letter):
    assert nm.revision_letter(n) == letter


def test_slugify_is_filesystem_safe():
    assert nm.slugify("Example Block / North #2") == "example-block-north-2"
    assert nm.slugify("") == ""


# ------------------------------------------------------------------ allocation
def test_first_allocation_starts_at_one(tmp_path):
    r = alloc(reg(tmp_path))
    assert r.number == "AUPT-2026-0001"
    assert r.revision == "A"


def test_numbers_increment_and_are_never_reused(tmp_path):
    p = reg(tmp_path)
    got = [alloc(p, data_fp=f"d{i}", block=f"block-{i}").number for i in range(5)]
    assert got == [f"AUPT-2026-{i:04d}" for i in range(1, 6)]
    assert len(set(got)) == 5


def test_rerendering_the_same_run_allocates_nothing(tmp_path):
    """A rebuild loop must not eat the sequence."""
    p = reg(tmp_path)
    first = alloc(p)
    again = alloc(p)
    assert (again.number, again.revision) == (first.number, first.revision)
    assert json.loads(p.read_text())["counters"]["2026"] == 1


def test_reprocessing_the_same_flight_bumps_the_revision(tmp_path):
    p = reg(tmp_path)
    a = alloc(p, config_fp="c1")
    b = alloc(p, config_fp="c2")
    assert b.number == a.number, "same flight data keeps its number"
    assert (a.revision, b.revision) == ("A", "B")


def test_a_reflight_gets_a_new_number(tmp_path):
    p = reg(tmp_path)
    a = alloc(p, data_fp="flight1")
    b = alloc(p, data_fp="flight2")
    assert b.number != a.number
    assert b.revision == "A", "new data starts a fresh revision sequence"


def test_year_scopes_the_counter(tmp_path):
    p = reg(tmp_path)
    a = alloc(p, data_fp="d1", year=2026)
    b = alloc(p, data_fp="d2", year=2027)
    assert a.number == "AUPT-2026-0001"
    assert b.number == "AUPT-2027-0001"


def test_two_clients_never_collide(tmp_path):
    p = reg(tmp_path)
    a = nm.allocate(p, client="Example Operator", project="example", block="north",
                    data_fp="d1", config_fp="c", year=2026)
    b = nm.allocate(p, client="Other Co", project="elsewhere", block="south",
                    data_fp="d2", config_fp="c", year=2026)
    assert a.number != b.number


# ------------------------------------------------------------------ fingerprints
def test_data_fingerprint_is_stable_and_distinguishes_content(tmp_path):
    a = tmp_path / "a.csv"; a.write_text("x" * 100)
    b = tmp_path / "b.csv"; b.write_text("y" * 200)
    fp1 = nm.data_fingerprint([a, b])
    fp2 = nm.data_fingerprint([b, a])          # order must not matter
    assert fp1 == fp2
    c = tmp_path / "c.csv"; c.write_text("z" * 300)
    assert nm.data_fingerprint([a, b, c]) != fp1


def test_config_fingerprint_ignores_key_order():
    assert nm.config_fingerprint({"a": 1, "b": 2}) == nm.config_fingerprint({"b": 2, "a": 1})
    assert nm.config_fingerprint({"a": 1}) != nm.config_fingerprint({"a": 2})


# ------------------------------------------------------------------ registry
def test_registry_survives_a_corrupt_file(tmp_path):
    p = reg(tmp_path)
    p.write_text("{not json")
    r = alloc(p)
    assert r.number == "AUPT-2026-0001"


def test_listing_reports_newest_first(tmp_path):
    p = reg(tmp_path)
    for i in range(3):
        alloc(p, data_fp=f"d{i}", block=f"b{i}")
    rows = nm.listing(p)
    assert [r["number"] for r in rows] == ["AUPT-2026-0003", "AUPT-2026-0002",
                                           "AUPT-2026-0001"]
    assert rows[0]["client"] == "Example Operator"


def test_lock_is_released_so_a_second_allocation_can_proceed(tmp_path):
    p = reg(tmp_path)
    alloc(p, data_fp="d1")
    assert not (tmp_path / "registry.json.lock").exists()
    alloc(p, data_fp="d2")
