"""Reject R check failures except the known Rust runtime symbol warning."""

import re
import sys
from pathlib import Path


log = Path(sys.argv[1]).read_text(encoding="utf-8")
status = re.findall(r"^Status: (.+)$", log, re.MULTILINE)
if len(status) != 1 or "ERROR" in status[0]:
    raise SystemExit(log)

if "WARNING" in status[0]:
    warnings = re.findall(
        r"^\* checking ([^\n]+?) \.\.\. WARNING\n(.*?)(?=^\* |\Z)",
        log,
        re.MULTILINE | re.DOTALL,
    )
    if len(warnings) != 1 or warnings[0][0] != "compiled code":
        raise SystemExit(log)

    report = warnings[0][1]
    matches = re.findall(
        r"^  Found [‘']([^’']+)[’'][^\n]*\n"
        r"    Object: [‘']rust/target/release/librustscore_r\.a[’']$",
        report,
        re.MULTILINE,
    )
    if (
        not matches
        or set(matches) - {"_exit", "exit", "abort"}
        or len(matches) != len(re.findall(r"^  Found ", report, re.MULTILINE))
    ):
        raise SystemExit(log)
    print("R CMD check reported only exit symbols from the static Rust runtime.")
