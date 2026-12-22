"""CLI for durable prepared training receipts. Never execute a model when reading a run."""
import argparse
import json
from pathlib import Path
import sqlite3


def add_commands(parser):
    modes = parser.add_subparsers(dest="kind", required=True)
    for name, help_text in (
        ("preflight", "Show real free memory and cache decisions for each node"),
        ("probe", "Review measured candidates, limits and the selected layout"),
        ("fixed", "Verify committed calls, rank positions and the final checkpoint"),
        ("elastic", "Review membership transitions and committed positions"),
        ("adaptive", "Verify an adaptive job's checkpoints and sample ranges"),
        ("resources", "Show recent samples from a resource database"),
        ("compare", "Compare matching solo, pair and three-node probes"),
        ("compare-layouts", "Compare serial controls across prepared MPS topologies"),
        ("compare-fit", "Compare completed fits, baseline first"),
        ("compare-audits", "Find the first divergent update in audited fixed fits"),
    ):
        sub = modes.add_parser(name, help=help_text)
        sub.add_argument("paths", type=Path, nargs="+" if name.startswith("compare") else 1)
        if name not in ("probe", "compare", "compare-layouts", "preflight", "resources"):
            sub.add_argument("--expect-samples", type=int)
            sub.add_argument("--expect-updates", type=int)
        if name in ("fixed", "probe", "preflight"):
            sub.add_argument("--expect-nodes", type=int)
        if name in ("probe", "compare"):
            sub.add_argument("--html", type=Path, help="New offline browser report")
        if name == "resources":
            size = sub.add_mutually_exclusive_group()
            size.add_argument("--limit", type=int, default=12, help="Last N records in the window")
            size.add_argument("--all", action="store_true", help="All matching samples, oldest first")
            sub.add_argument("--since", help="Inclusive ISO 8601 time with UTC offset")
            sub.add_argument("--until", help="Exclusive ISO 8601 time with UTC offset")
        if name == "probe":
            sub.add_argument("--require-complete", action="store_true", help="Return nonzero for a budget cutoff")
        if name == "compare":
            sub.add_argument("--min-gain", type=float, default=.05)
        sub.set_defaults(handler=inspect)
    from . import compare_epochs, epoch_receipt
    for module, name, help_text in (
        (epoch_receipt, "epoch", "Verify a full fit and its probe and export JSON and CSV"),
        (compare_epochs, "compare-epochs", "Compare two solos and both coordinator directions"),
    ):
        sub = modes.add_parser(name, help=help_text)
        module.arguments(sub)
        sub.set_defaults(handler=inspect)


def inspect(args):
    try:
        read_receipt(args)
    except (KeyError, IndexError, TypeError, sqlite3.Error) as exc:
        raise ValueError(f"Incomplete or incompatible {args.kind} evidence ({exc})") from exc


def read_receipt(args):
    from . import inspect_run as reader
    if args.kind == "epoch":
        from .epoch_receipt import export
        return export(args)
    if args.kind == "compare-epochs":
        from .compare_epochs import compare
        return compare(args)
    run = args.paths[0]
    if args.kind == "compare":
        if not 0 <= args.min_gain < 1:
            raise ValueError("--min-gain must be in [0, 1)")
        result = reader.compare(args.paths, args.min_gain)
    elif args.kind == "compare-layouts":
        result = reader.compare_layouts(args.paths)
    elif args.kind in ("compare-audits", "compare-fit"):
        compare = reader.compare_audits if args.kind == "compare-audits" else reader.compare_fit
        result = compare(args.paths, verify_slots=True)
    elif args.kind == "resources":
        result = reader.resources(run, limit=None if args.all else args.limit, since=args.since, until=args.until)
    elif args.kind == "fixed":
        result = reader.verify_fixed(run, reader.fixed(run))
        result["nodes"] = result["rank_counts"][0]
    elif args.kind == "elastic":
        if "elastic" not in json.loads((run / "session.json").read_text()):
            raise ValueError("Expected an elastic training session")
        result = reader.fixed(run)
    else:
        result = {"preflight": reader.preflight, "adaptive": reader.adaptive,
                  "probe": reader.probe}[args.kind](run)
    for key in ("samples", "updates", "nodes"):
        value = getattr(args, "expect_" + key, None)
        if value is not None and (value <= 0 or result.get(key) != value or
                                  (key != "nodes" and result.get("phase") != "complete")):
            if args.kind == "preflight" and key == "nodes":
                raise ValueError(f"Expected {value} nodes at startup, found {result.get(key)}. "
                                 "For elastic training check the initial pool here and inspect elastic for trials.")
            raise ValueError(f"Expected {value} {key} from a complete run, found {result.get(key)}")
    if getattr(args, "html", None):
        with args.html.open("x", encoding="utf-8") as f:
            f.write(reader.probe_html(result))
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.kind == "probe" and result.get("status") == "no_plan":
        raise SystemExit(1)
    if args.kind == "probe" and args.require_complete and result["partial"]:
        raise ValueError("Partial probe. Repeat qualification in a new run directory.")
    if args.kind == "preflight" and not result["ready"]:
        raise SystemExit(1)
    if args.kind in ("compare-audits", "compare-layouts") and not result["matched"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_commands(parser)
    inspect(parser.parse_args())
