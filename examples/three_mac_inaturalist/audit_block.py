"""Compatibility entry point for the wheel's native MPS audit command."""
import sys

from lulouchi.__main__ import main

if __name__ == "__main__":
    main(["train", "audit-block", *sys.argv[1:]])
