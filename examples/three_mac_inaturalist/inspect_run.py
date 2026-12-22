"""Compatibility entry point. Use lulouchi inspect with the installed wheel."""
from lulouchi.reports.inspect_run import adaptive, audit_rows, compare, compare_audits, compare_fit, digest, fixed, fixed_rows, probe, probe_html, resources
from lulouchi.reports.cli import main

if __name__ == "__main__":
    main()
