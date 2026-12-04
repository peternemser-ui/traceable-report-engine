"""Report identifiers, allocated from a registry so they are unique for good.

A report number is a promise: quote it in an email two years from now and everyone
must agree which survey it means. That rules out deriving it from anything mutable -
a folder name, a date, a client string someone might retype differently.

The scheme:

    AUPT-2026-0014 Rev B
    ^^^^ ^^^^ ^^^^     ^
    |    |    |        revision, bumped each time the same data is re-issued
    |    |    sequential within the year, never reused
    |    year of first issue
    issuer

Two rules decide whether something gets a new number or a new revision, and they
follow from what the client is holding:

    same flight data, reprocessed   -> same number, next revision letter
    new flight data (a re-fly)      -> a new number

so a block flown twice has two numbers, and a report reissued after a processing fix
has one number and two revisions. Re-rendering an unchanged run is idempotent and
allocates nothing, which means a rebuild loop cannot silently eat the sequence.

The registry is a single JSON file written atomically under a lock. It is the only
piece of state in the system and it should live in version control alongside the
survey tree.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import re
import time

REGISTRY_VERSION = 1
LOCK_TIMEOUT_S = 20.0


# --------------------------------------------------------------------------
# identity
# --------------------------------------------------------------------------
@dataclass
class ReportId:
    number: str          # AUPT-2026-0014
    revision: str        # A, B, ... Z, AA
    slug: str            # example-north
    issued: str          # ISO date
    client: str = ""
    project: str = ""
    block: str = ""

    @property
    def full(self) -> str:
        return f"{self.number} Rev {self.revision}"

    @property
    def stem(self) -> str:
        """Filename stem shared by every deliverable in this issue."""
        base = f"{self.number}_Rev{self.revision}"
        return f"{base}_{self.slug}" if self.slug else base

    def to_dict(self) -> dict:
        d = asdict(self)
        d["full"] = self.full
        d["stem"] = self.stem
        return d


def slugify(*parts: str, maxlen: int = 48) -> str:
    s = "-".join(p for p in parts if p)
    s = re.sub(r"[^0-9a-zA-Z]+", "-", s.lower()).strip("-")
    return re.sub(r"-+", "-", s)[:maxlen].strip("-")


def revision_letter(n: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA. Spreadsheet-column ordering, so it sorts."""
    out = ""
    n += 1
    while n > 0:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


# --------------------------------------------------------------------------
# fingerprints
# --------------------------------------------------------------------------
def data_fingerprint(paths, full_content: bool = False) -> str:
    """Identity of the flight data itself, so a re-fly is distinguishable.

    By default this hashes sorted (name, size) pairs, which is instant and stable
    across copies and re-downloads. `full_content` hashes the bytes instead - exact
    but it reads every file, which for a survey is hundreds of megabytes.
    """
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        if not p.is_file():
            continue
        h.update(p.name.encode("utf8"))
        if full_content:
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(str(p.stat().st_size).encode("ascii"))
    return h.hexdigest()[:16]


def processing_keys(cfg_dict: dict, drop_sections=("report", "brand", "output"),
                    drop_paths=True) -> dict:
    """The parts of a config that change the numbers, and nothing else.

    File locations, branding and output switches are stripped: moving the survey
    tree to another drive must not look like a reprocessing, and re-rendering a
    report with a different logo is not a new revision of the data.
    """
    path_like = ("dir", "path", "paths", "logs", "registry", "narrative",
                 "cache", "template", "glob")
    out = {}
    for sec, val in (cfg_dict or {}).items():
        if sec in drop_sections:
            continue
        if isinstance(val, dict):
            out[sec] = {k: v for k, v in val.items()
                        if not (drop_paths and any(t in k for t in path_like))}
        else:
            out[sec] = val
    return out


def config_fingerprint(cfg_dict: dict, version: str | None = None) -> str:
    """Identity of the processing, so a reprocessed survey is a new revision.

    The package version is folded in: the same config run through different code
    can produce different numbers, and a report registry that cannot tell those
    apart is worse than no registry. Within one version, config identity governs.
    """
    if version is None:
        try:
            from . import __version__ as version
        except Exception:
            version = "unknown"
    blob = json.dumps({"cfg": cfg_dict, "magsurvey": version},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
def _empty(issuer: str) -> dict:
    return {"version": REGISTRY_VERSION, "issuer": issuer, "counters": {}, "reports": {}}


def load(path: Path, issuer: str = "AUPT") -> dict:
    p = Path(path)
    if not p.exists():
        return _empty(issuer)
    try:
        reg = json.loads(p.read_text(encoding="utf8"))
    except Exception:
        return _empty(issuer)
    reg.setdefault("counters", {})
    reg.setdefault("reports", {})
    reg.setdefault("issuer", issuer)
    return reg


def _save(path: Path, reg: dict):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(reg, indent=1, sort_keys=False), encoding="utf8")
    os.replace(tmp, p)          # atomic on every platform we target


class _Lock:
    """Cooperative file lock. One machine, one operator - this is sufficient."""

    def __init__(self, path: Path, timeout: float = LOCK_TIMEOUT_S):
        self.path = Path(str(path) + ".lock")
        self.timeout = timeout
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                if time.time() - start > self.timeout:
                    # a crashed run must not block the next one for ever
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                time.sleep(0.05)

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        try:
            self.path.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------
# allocation
# --------------------------------------------------------------------------
def allocate(registry_path, *, client: str, project: str, block: str,
             data_fp: str, config_fp: str, issuer: str = "AUPT",
             year: int | None = None, run_id: str = "",
             issued: str | None = None, dry_run: bool = False) -> ReportId:
    """Return the identifier for this survey, allocating or revising as needed.

    Idempotent: the same (data, config) pair always returns the same number and
    revision, so re-rendering a report never consumes a number.
    """
    registry_path = Path(registry_path)
    year = year or dt.date.today().year
    issued = issued or dt.date.today().isoformat()
    slug = slugify(block or project or client)

    with _Lock(registry_path):
        reg = load(registry_path, issuer)

        # ---- has this flight data been issued before?
        number = None
        for num, rec in reg["reports"].items():
            if rec.get("data_fingerprint") == data_fp:
                number = num
                break

        if number is None:
            n = int(reg["counters"].get(str(year), 0)) + 1
            reg["counters"][str(year)] = n
            number = f"{issuer}-{year}-{n:04d}"
            reg["reports"][number] = {
                "client": client, "project": project, "block": block,
                "slug": slug, "data_fingerprint": data_fp,
                "first_issued": issued, "revisions": []}

        rec = reg["reports"][number]
        revs = rec["revisions"]

        # ---- same processing as an existing revision? then this is a re-render
        for r in revs:
            if r.get("config_fingerprint") == config_fp:
                _save(registry_path, reg)
                return ReportId(number=number, revision=r["revision"], slug=rec["slug"],
                                issued=r["issued"], client=rec.get("client", ""),
                                project=rec.get("project", ""), block=rec.get("block", ""))

        letter = revision_letter(len(revs))
        # A trial run must not consume a revision letter. Reprocessing the same
        # block four times to compare options would otherwise issue Revs B, C, D
        # and E for three experiments and one report, and the registry is meant
        # to be the ledger of what was sent to a client, not of what was tried.
        if dry_run:
            return ReportId(number=number, revision=letter, slug=rec["slug"],
                            issued=issued, client=rec.get("client", ""),
                            project=rec.get("project", ""), block=rec.get("block", ""))
        revs.append({"revision": letter, "issued": issued,
                     "config_fingerprint": config_fp, "run": run_id})
        _save(registry_path, reg)
        return ReportId(number=number, revision=letter, slug=rec["slug"], issued=issued,
                        client=rec.get("client", ""), project=rec.get("project", ""),
                        block=rec.get("block", ""))


def lookup(registry_path, number: str) -> dict | None:
    return load(Path(registry_path)).get("reports", {}).get(number)


def listing(registry_path) -> list[dict]:
    """Every report ever issued, newest first - the portfolio view."""
    reg = load(Path(registry_path))
    out = []
    for num, rec in reg.get("reports", {}).items():
        revs = rec.get("revisions", [])
        last = revs[-1] if revs else {}
        out.append({"number": num, "revision": last.get("revision", ""),
                    "client": rec.get("client", ""), "project": rec.get("project", ""),
                    "block": rec.get("block", ""),
                    "first_issued": rec.get("first_issued", ""),
                    "last_issued": last.get("issued", ""),
                    "n_revisions": len(revs)})
    return sorted(out, key=lambda r: r["number"], reverse=True)
