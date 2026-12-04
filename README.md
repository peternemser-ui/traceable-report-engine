# Traceable Report Engine

A document renderer where **every number in the output can be traced to the input that produced it**,
and a claim the data does not support fails the build instead of printing.

MIT licensed. Python, Jinja2, no network.

## Why this exists

A technical report is a chain of custody that happens to look like prose. Someone reads
"susceptibility 0.0065 SI" or "crossover residual 1.31 nT RMS" and acts on it — sites a trench, signs
a lease extension, writes a cheque. The number has to be the one the computation actually produced,
and it has to still be that number three revisions later.

The failure mode is not a crash. It is a report that renders beautifully with a figure that no longer
matches its caption, a table that quietly prints `0` where the input was missing, or a conclusion left
over from the previous revision that the new data no longer supports. Every one of those looks exactly
like a correct report.

The rules this engine already follows, and which the work is to make *provable*:

- **The machine writes every number; a person writes the geology.** Figures, tables and verdicts render
  from a machine-produced JSON. The interpretation is a separately authored file, and a section nobody
  has written prints "Interpretation not yet authored" rather than being invented.
- **A check that cannot be answered returns NOT DEMONSTRATED**, never a quiet pass.
- **Missing values render as em-dashes, never zeros** — and there is a test for exactly that, because
  a zero is a measurement and an em-dash is an absence, and conflating them is how a report lies.

## The hard core

Those rules are currently conventions enforced by discipline and a handful of unit tests. Discipline is
not a control. The work is to make traceability a property the build checks:

- **Provenance of every rendered value.** Each number that reaches the page carries the input field and
  the computation that produced it, so a reader — or a tool — can walk backwards from any figure in the
  document to the data.
- **Mutation as the test.** Change one input and exactly the dependent outputs change: no more, which
  would mean a stale value had been baked in; no fewer, which would mean something is hard-coded. This
  is a property test over the whole document, not an assertion about one field.
- **Unsupported claims fail the build.** An authored sentence that asserts something the QC report
  grades as not demonstrated should stop the render, not print alongside the evidence contradicting it.
- **Revision identity.** The same data reprocessed advances a revision; different data gets a new
  number. Both bound to content fingerprints rather than to someone remembering.

## The bar

> For any input document: no value appears in the rendered output that is not derived from an input.
> Mutating any single input changes exactly the set of outputs that depend on it — verified by
> differential rendering across randomised mutations, not by a fixed list of assertions. An authored
> claim contradicted by the machine's own grading fails the build and names the contradiction.

## What is here today

Extracted from `magsurvey`, a drone-magnetometer processing pipeline that produces geophysical survey
reports.

| Module | Lines | What it does |
|---|---|---|
| `src/traceport/report.py` | 710 | Assembles the document from the machine-produced JSON and the authored narrative |
| `src/traceport/render.py` | 401 | Rendering, figure placement and the formatting rules, including em-dash-not-zero |
| `src/traceport/config.py` | 526 | Inheriting configuration tree with load-time validation |
| `src/traceport/naming.py` | ~230 | Identifier allocation and revision binding against split data/config fingerprints |
| `src/traceport/templates/` | | The document template |

51 tests pass:

```
pip install -e ".[test]"
pytest
```

**What is not here, and is the work:** the provenance graph itself, differential rendering under
mutation, and build-time contradiction detection between authored claims and machine grading.

## Data

No real survey data, coordinates or client identifiers. Test fixtures are invented.

## Licence

MIT, see `LICENSE`. `magsurvey` itself remains private; this subsystem is published on its own. One
test that exercised the Monte Carlo section lives with that module, in a separate repository.
