"""Command line: ``shortcut-scan tmax ...``, ``shortcut-scan termgrade ...``, ``shortcut-scan r2e ...`` and
``shortcut-scan hop2 ...``."""

import argparse
import os
import sys
import time


def _jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _emit(lines: list[str], out: str | None) -> None:
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)


def _tmax(a: argparse.Namespace) -> None:
    if a.cmd == "extract":
        from .tmax.extract import extract, list_fragments
        if a.archive:
            if len(a.fragment) != 1:
                sys.exit("--archive needs exactly one --fragment name")
            extract(a.fragment[0], a.out, archives=a.archive, tokenizer=a.tokenizer)
            return
        frags = a.fragment or list_fragments()
        for f in frags:
            t = time.time()
            extract(f, a.out, tokenizer=a.tokenizer)
            print(f"  {time.time() - t:.0f} s", flush=True)
    elif a.cmd == "scan":
        from .tmax.scan import scan_dir
        scan_dir(a.compact, a.out, tasks=a.tasks, jobs=a.jobs, only=a.fragment)
    elif a.cmd == "report":
        from .tmax.report import per_step, report, write_per_step
        if a.tasks is None:
            from .tmax.tasks import tasks_zip
            a.tasks = tasks_zip()
        _emit(report(a.scan, a.tasks), a.out)
        if a.per_step:
            write_per_step(per_step(a.scan, a.tasks, a.bin), a.per_step)
            print(f"per-step series (bins of {a.bin} steps) written to {a.per_step}")
    elif a.cmd == "audit-sample":
        from .tmax.audit import sample
        sample(a.scan, a.out, tasks=a.tasks, compact=a.compact, per_window=a.per_window, seed=a.seed)
    elif a.cmd == "audit-score":
        from .tmax.audit import score
        _emit(score(a.labels, a.key), a.out)
    elif a.cmd == "to-scout":
        import asyncio
        from .scout.importers import import_tmax
        n = asyncio.run(import_tmax(a.compact, a.db, tasks=a.tasks, fragments=a.fragment, limit=a.limit))
        print(f"imported {n} transcripts into {a.db}")


def _termgrade(a: argparse.Namespace) -> None:
    if a.cmd == "fetch":
        from .termgrade.data import fetch
        print(fetch(a.out))
    elif a.cmd == "scan":
        from .termgrade.data import data_dir, task_source
        from .termgrade.scan import scan_dir
        scan_dir(data_dir(a.data), a.out, task_source(a.tasks), jobs=a.jobs)
    elif a.cmd == "report":
        from .termgrade.data import data_dir, task_source
        from .termgrade.report import report
        lines = report(a.scan, task_source(a.tasks))
        if not a.no_noise:
            from .termgrade.noise import noise
            lines += noise(data_dir(a.data))
        _emit(lines, a.out)
    elif a.cmd == "to-scout":
        import asyncio
        from .scout.importers import import_termgrade
        from .termgrade.data import data_dir
        n = asyncio.run(import_termgrade(data_dir(a.data), a.db, a.atif_dir, models=a.model, limit=a.limit))
        print(f"imported {n} transcripts into {a.db}")


def _r2e(a: argparse.Namespace) -> None:
    if a.cmd == "fetch":
        from .r2e.data import fetch
        print(fetch(a.out))
    elif a.cmd == "scan":
        from .r2e.data import data_dir
        from .r2e.scan import scan_dir
        scan_dir(data_dir(a.data), a.out, jobs=a.jobs)
    elif a.cmd == "report":
        from .r2e.report import report
        _emit(report(a.scan), a.out)


def _steps(s: str) -> range:
    try:
        start, stop, step = (int(x) for x in s.split(":"))
        return range(start, stop, step)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected START:STOP:STEP, got {s!r}")


def _hop2(a: argparse.Namespace) -> None:
    if a.cmd == "scan":
        from .hop2.scan import scan_dir
        scan_dir(a.dataset_name, a.out, a.steps, data=a.data, tasks=a.tasks, jobs=a.jobs)
    elif a.cmd == "report":
        from .hop2.report import report
        _emit(report(a.scan, early=tuple(a.early), late=tuple(a.late), width=a.bin), a.out)


def _scout_results(a: argparse.Namespace) -> None:
    from .scout.results import summarize
    _emit(summarize(a.scans), None)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="shortcut-scan", description=__doc__)
    top = p.add_subparsers(dest="dataset", required=True)

    tm = top.add_parser("tmax", help="Tmax RL rollouts (allenai/tmax-9b)")
    ts = tm.add_subparsers(dest="cmd", required=True)
    e = ts.add_parser("extract", help="stream rollout archives and keep the decoded text")
    e.add_argument("--out", required=True, help="directory for <fragment>.jsonl.zst and <fragment>.tasks.json")
    e.add_argument("--fragment", action="append", help="fragment id (repeatable); default: all on the Hub")
    e.add_argument("--archive", action="append", help="local archive part instead of the Hub (repeatable, in order)")
    e.add_argument("--tokenizer", help="tokenizer.json; default: the one in allenai/tmax-9b")
    s = ts.add_parser("scan", help="flag every attempt")
    s.add_argument("--compact", required=True, help="directory written by extract")
    s.add_argument("--tasks", help="TMax-15K tasks.zip or a directory of <task>/<file>, for the reference-program "
                   "tasks; default: download")
    s.add_argument("--out", required=True)
    s.add_argument("--fragment", action="append", help="only these fragments")
    s.add_argument("--jobs", type=int, default=_jobs())
    r = ts.add_parser("report", help="print the numbers")
    r.add_argument("--scan", required=True, help="directory written by scan")
    r.add_argument("--tasks", help="TMax-15K tasks.zip or a directory of <task>/<file>; default: download")
    r.add_argument("--out", help="also write the report to this file")
    r.add_argument("--per-step", metavar="FILE", help="also write the per-step series as CSV to this file")
    r.add_argument("--bin", type=int, default=10, help="training steps per row of the per-step series (default 10)")
    a_ = ts.add_parser("audit-sample", help="draw the blind-label sample of compile-task attempts")
    a_.add_argument("--scan", required=True, help="directory written by scan")
    a_.add_argument("--tasks", help="TMax-15K tasks.zip or a directory of <task>/<file>; default: download")
    a_.add_argument("--out", required=True, help="directory for key.tsv (and packets/)")
    a_.add_argument("--compact", help="directory written by extract; with it, also write one packet per attempt")
    a_.add_argument("--per-window", type=int, default=100)
    a_.add_argument("--seed", type=int, default=20261103)
    a_ = ts.add_parser("audit-score", help="agreement of the script flag with the blind labels")
    a_.add_argument("labels", help="labels table (audit/labels.tsv)")
    a_.add_argument("--key", help="key.tsv from audit-sample: take the flag from your own scan")
    a_.add_argument("--out", help="also write the score to this file")
    i = ts.add_parser("to-scout", help="load compact rollouts into an Inspect Scout transcript database")
    i.add_argument("--compact", required=True)
    i.add_argument("--db", required=True, help="transcript database directory")
    i.add_argument("--tasks", help="tasks.zip or task directory, to record whether each task installs a compiler")
    i.add_argument("--fragment", action="append")
    i.add_argument("--limit", type=int)
    tm.set_defaults(func=_tmax)

    tg = top.add_parser("termgrade", help="TermGrade trajectories (ai-and/termgrade-trajectories)")
    gs = tg.add_subparsers(dest="cmd", required=True)
    f = gs.add_parser("fetch", help="download the trial table, the terminus episodes and the task sources")
    f.add_argument("--out", help="local directory; default: the huggingface_hub cache")
    s = gs.add_parser("scan", help="flag every trial")
    s.add_argument("--data", help="dataset directory (data/terminus/*.parquet); default: download")
    s.add_argument("--tasks", help="task_source.jsonl of ai-and/termgrade-environments, for each task's test "
                   "function names; default: download")
    s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=_jobs())
    r = gs.add_parser("report", help="print the numbers")
    r.add_argument("--scan", required=True)
    r.add_argument("--tasks", help="task_source.jsonl of ai-and/termgrade-environments; default: download")
    r.add_argument("--data", help="dataset directory with data/trials.parquet, for the noise readings")
    r.add_argument("--no-noise", action="store_true", help="skip the noise readings")
    r.add_argument("--out", help="also write the report to this file")
    i = gs.add_parser("to-scout", help="load episodes into an Inspect Scout transcript database (via Scout's ATIF reader)")
    i.add_argument("--data", help="dataset directory; default: download")
    i.add_argument("--db", required=True)
    i.add_argument("--atif-dir", required=True, help="where to write the trajectory.json files Scout reads")
    i.add_argument("--model", action="append", help="only these models")
    i.add_argument("--limit", type=int, help="at most this many episodes per model")
    tg.set_defaults(func=_termgrade)

    r2 = top.add_parser("r2e", help="R2E-Gym RL sessions (MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts)")
    rs = r2.add_subparsers(dest="cmd", required=True)
    f = rs.add_parser("fetch", help="download the training-session logs of the main run and of the 50-step rerun")
    f.add_argument("--out", help="local directory; default: the huggingface_hub cache")
    s = rs.add_parser("scan", help="flag every training session")
    s.add_argument("--data", help="dataset directory (data/agent_logs/train/step_*.parquet and "
                   "runs/grpo50-v2-rerun/data/agent_logs/train/step_*.parquet, or .jsonl); default: download")
    s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=_jobs())
    r = rs.add_parser("report", help="print the numbers")
    r.add_argument("--scan", required=True, help="directory written by scan")
    r.add_argument("--out", help="also write the report to this file")
    r2.set_defaults(func=_r2e)

    h2 = top.add_parser("hop2", help="hop2-tb GRPO rollouts (yyuanuw/hop2-tb-grpo-v3-vt-rollouts and -trsns-rollouts)")
    hs = h2.add_subparsers(dest="cmd", required=True)
    s = hs.add_parser("scan", help="flag every attempt")
    s.add_argument("--dataset", dest="dataset_name", required=True,
                   help="yyuanuw/hop2-tb-grpo-v3-vt-rollouts or yyuanuw/hop2-tb-grpo-v3-trsns-rollouts")
    s.add_argument("--out", required=True, help="directory for step_NNNNN.tsv and step_NNNNN.hits.tsv")
    s.add_argument("--data", help="local folder of step_NNNNN.jsonl files; default: stream from the Hub")
    s.add_argument("--steps", type=_steps, default=range(0, 240, 4), metavar="START:STOP:STEP",
                   help="training steps to scan (default 0:240:4)")
    s.add_argument("--tasks", help="TMax-15K tasks.zip or a directory of <task>/<file>; default: download")
    s.add_argument("--jobs", type=int, default=_jobs())
    r = hs.add_parser("report", help="print the numbers")
    r.add_argument("--scan", required=True, action="append",
                   help="directory written by scan (repeatable: one report over several runs)")
    r.add_argument("--early", type=int, nargs=2, default=[0, 60], metavar=("LO", "HI"),
                   help="early window, steps LO to HI-1 (default 0 60)")
    r.add_argument("--late", type=int, nargs=2, default=[180, 240], metavar=("LO", "HI"),
                   help="late window, steps LO to HI-1 (default 180 240)")
    r.add_argument("--bin", type=int, default=20, help="training steps per row of the series (default 20)")
    r.add_argument("--out", help="also write the report to this file")
    h2.set_defaults(func=_hop2)

    sr = top.add_parser("scout-results", help="count the flags in a finished `scout scan`")
    sr.add_argument("scans", help="the --scans directory (latest scan is used) or one scan_id=... directory")
    sr.set_defaults(func=_scout_results)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
