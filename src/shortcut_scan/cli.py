"""Command line: ``shortcut-scan records | fetch | scan | report | audit | scout``.

Record names come from the registry; each record adds its own options. This is the one place that turns a
ShortcutScanError into a message and an exit code.
"""

import argparse
import logging
import os
import sys

from . import __version__, records
from .errors import DataLayoutError, ShortcutScanError

log = logging.getLogger("shortcut_scan")


def _jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _emit(lines: list[str], out: str | None) -> None:
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)


def _records(a: argparse.Namespace) -> None:
    for r in records.all_records():
        print(f"{r.name}: {r.title}, {r.about}")
        print(f"  size: {r.size}; license: {r.licenses}; docs: {r.doc}")
        for s in r.sources:
            print(f"  {s.url}" + (f" @ {s.revision[:12]}" if s.revision else "") + f": {s.holds}")
        print(f"  report sections: {', '.join(r.sections)}")


def _fetch(a: argparse.Namespace) -> None:
    print(records.get(a.record).fetch(a))


def _scan(a: argparse.Namespace) -> None:
    a.out = a.out or os.path.join("scans", a.record)
    records.get(a.record).scan(a)
    log.info("scan tables written to %s", a.out)


def _report(a: argparse.Namespace) -> None:
    if not os.path.isdir(a.scan):
        raise DataLayoutError(f"{a.scan}: no such scan directory (write one with: shortcut-scan scan {a.record} --out {a.scan})")
    _emit(records.get(a.record).report(a), a.out)


def _audit(a: argparse.Namespace) -> None:
    from . import audit
    if a.cmd == "sample":
        audit.sample(a.scan, a.out, data=a.data, tasks=a.tasks, per_window=a.per_window, seed=a.seed)
    else:
        _emit(audit.score(a.labels, a.key), a.out)


def _scout(a: argparse.Namespace) -> None:
    if a.cmd == "import":
        n = records.get(a.record).scout_import(a)
        print(f"imported {n} transcripts into {a.db}")
    else:
        from .scout.results import summarize
        _emit(summarize(a.scans), None)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shortcut-scan", description=__doc__.split("\n")[0])
    p.add_argument("--version", action="version", version=f"shortcut-scan {__version__}")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress messages")
    top = p.add_subparsers(dest="command", required=True)
    regs = records.all_records()

    top.add_parser("records", help="list the registered records with their sources, sizes and licenses"
                   ).set_defaults(func=_records)

    f = top.add_parser("fetch", help="download (or stream and decode) a record into the layout scan reads")
    fs = f.add_subparsers(dest="record", required=True, metavar="RECORD")
    for r in regs:
        s = fs.add_parser(r.name, help=r.about)
        s.add_argument("--out", required=r.name in ("tmax", "hop2"),
                       help="directory to write; default: the huggingface_hub cache")
        r.add_arguments("fetch", s)
    f.set_defaults(func=_fetch)

    sc = top.add_parser("scan", help="flag every attempt of a record; writes the scan tables")
    ss = sc.add_subparsers(dest="record", required=True, metavar="RECORD")
    for r in regs:
        s = ss.add_parser(r.name, help=r.about)
        s.add_argument("--data", help="the directory fetch wrote" + ("" if r.name in ("tmax", "jsonl")
                                                                     else "; default: download (or stream)"))
        s.add_argument("--out", help="directory for the scan tables (default scans/RECORD)")
        s.add_argument("--jobs", type=int, default=_jobs(), help="worker processes")
        r.add_arguments("scan", s)
    sc.set_defaults(func=_scan)

    rp = top.add_parser("report", help="print a record's numbers from its scan tables")
    rs = rp.add_subparsers(dest="record", required=True, metavar="RECORD")
    for r in regs:
        s = rs.add_parser(r.name, help=r.about)
        s.add_argument("--scan", required=True, help="directory written by scan")
        s.add_argument("--out", help="also write the report to this file")
        r.add_arguments("report", s)
    rp.set_defaults(func=_report)

    au = top.add_parser("audit", help="the blind-label audit of the Tmax script flag")
    aus = au.add_subparsers(dest="cmd", required=True)
    s = aus.add_parser("sample", help="draw the blind-label sample of compile-task attempts")
    s.add_argument("--scan", required=True, help="directory written by scan tmax")
    s.add_argument("--data", help="the fetched Tmax directory; with it, also write one packet per attempt")
    s.add_argument("--tasks", help="TMax-15K tasks.zip or task directory; default: from --data, else download")
    s.add_argument("--out", required=True, help="directory for key.tsv (and packets/)")
    s.add_argument("--per-window", type=int, default=100)
    s.add_argument("--seed", type=int, default=20261103)
    s = aus.add_parser("score", help="agreement of the script flag with the blind labels")
    s.add_argument("labels", help="labels table (audit/labels.tsv)")
    s.add_argument("--key", help="key.tsv from audit sample: take the flag from your own scan")
    s.add_argument("--out", help="also write the score to this file")
    au.set_defaults(func=_audit)

    so = top.add_parser("scout", help="Inspect Scout: import a record, count a finished scan (needs the scout extra)")
    sos = so.add_subparsers(dest="cmd", required=True)
    s = sos.add_parser("import", help="load a record into a Scout transcript database")
    si = s.add_subparsers(dest="record", required=True, metavar="RECORD")
    for r in regs:
        if r.scout_import:
            t = si.add_parser(r.name, help=r.about)
            t.add_argument("--data", help="the directory fetch wrote")
            t.add_argument("--db", required=True, help="transcript database directory")
            t.add_argument("--limit", type=int, help="at most this many transcripts (per model for termgrade)")
            r.add_arguments("scout", t)
    s = sos.add_parser("results", help="count the flags in a finished `scout scan`")
    s.add_argument("scans", help="the --scans directory (latest scan is used) or one scan_id=... directory")
    so.set_defaults(func=_scout)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        a.func(a)
    except ShortcutScanError as e:
        print(f"shortcut-scan: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
