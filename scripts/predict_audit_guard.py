"""Portable Python-level input guard; this is NOT an OS security sandbox.

This blocks Python-audited file/network access in our prediction entry points.
Native extensions can bypass Python hooks. Use the macOS backend for OS-enforced
evidence; portable reports must keep the weaker-backend label.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys


def install_guard(root, bundle):
    root, bundle = Path(root).resolve(), Path(bundle).resolve()
    blocked = [(root/"amp_data").resolve(), (Path.home()/"Downloads").resolve(),
               (root/"experiments").resolve()]
    runs = (root/"runs").resolve()

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("Portable inference guard denies network access")
        if event != "open" or not args or isinstance(args[0], int):
            return
        try:
            path = Path(args[0]).resolve()
        except (TypeError, ValueError):
            return
        if path.is_relative_to(bundle):
            return
        if any(path.is_relative_to(p) for p in blocked) or path.is_relative_to(runs):
            raise PermissionError(f"Portable inference guard denies raw training/scoring access: {path}")

    sys.addaudithook(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True)
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args()
    script, bundle = Path(args.script).resolve(), Path(args.bundle).resolve()
    install_guard(script.parents[1], bundle)
    sys.argv = [str(script), "--bundle", str(bundle)]
    runpy.run_path(str(script), run_name="__main__")
    # Keep portable results distinguishable even though the legacy child report
    # text predates this backend.
    path = bundle/"access_audit.json"
    audit = json.loads(path.read_text())
    audit["isolation_backend"] = "python-audit"
    audit["os_enforced"] = False
    path.write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main()
