"""Counts from a finished ``scout scan`` of the shortcut-scan scanners."""

import json
import os
from collections import Counter

from .._readers import require
from ..errors import DataLayoutError


def summarize(scan_location: str) -> list[str]:
    """One line per scanner and kind: how many transcripts were flagged, out of how many scanned."""
    pd = require("pandas", "scout")
    scout = require("inspect_scout", "scout")
    if not os.path.basename(os.path.normpath(scan_location)).startswith("scan_id="):
        runs = sorted((os.path.join(scan_location, d) for d in os.listdir(scan_location) if d.startswith("scan_id=")),
                      key=os.path.getmtime)
        if not runs:
            raise DataLayoutError(f"no scan_id=... directory in {scan_location}")
        scan_location = runs[-1]
    out = [f"scan {os.path.basename(os.path.normpath(scan_location))}"]
    for name, df in scout.scan_results_df(scan_location).scanners.items():
        hits, n, skipped = Counter(), 0, 0
        for v in df["value"]:
            if isinstance(v, str) and v.startswith("{"):
                v = json.loads(v)
            if not isinstance(v, (dict, str, bool)) and pd.isna(v):
                skipped += 1
                continue
            n += 1
            for k, flag in (v.items() if isinstance(v, dict) else [("flagged", v)]):
                hits[k] += flag is True or flag in ("true", "True")
        note = f" ({skipped} not applicable)" if skipped else ""
        out.append(f"{name}: {n} transcripts{note}; " + ", ".join(f"{k} {c}" for k, c in hits.items()))
    return out
