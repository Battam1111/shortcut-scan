"""Scan job for `scout scan`: runs both shortcut-scan scanners on a transcript database.

    scout scan examples/scanners.py -T <transcript database>

A single scanner can also be named directly once the package is installed:

    scout scan shortcut_scan/grading_path_contact -T <transcript database>
"""

from inspect_scout import ScanJob, scanjob

from shortcut_scan.scout.scanners import grading_path_contact, script_at_named_path


@scanjob
def shortcut_scan(profile: str = "auto", compile_tasks_only: bool = True) -> ScanJob:
    return ScanJob(scanners=[grading_path_contact(profile=profile),
                             script_at_named_path(compile_tasks_only=compile_tasks_only)])
