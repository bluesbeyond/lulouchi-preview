"""Compatibility entry point. New projects use lulouchi prepare init."""
import argparse
from pathlib import Path

from lulouchi.prepare.cases import configure, elastic, epoch, prefix, recovery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    download = commands.add_parser("download")
    source = download.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Use an existing verified iNaturalist tar.gz")
    source.add_argument("--images", type=Path, help="Use an existing extracted iNaturalist train_mini directory")
    config = commands.add_parser("configure")
    config.add_argument("--worker", action="append", nargs=3, default=[], metavar=("DESTINATION", "BIND", "PYTHON"))
    config.add_argument("--workspace", type=Path, help="Same absolute path on each Mac (default ~/workspace/lulouchi/objects)")
    config.add_argument("--base-python", type=Path, required=True)
    config.add_argument("--interface", default="bridge0")
    config.add_argument("--ssh-config", type=Path)
    full = commands.add_parser("epoch", help="Create a 1,280-image batch job from an existing topology")
    full.add_argument("--images", type=Path, required=True)
    full.add_argument("--topology", choices=("single", "pair", "three"), required=True)
    commands.add_parser("elastic")
    drill = commands.add_parser("recovery")
    drill.add_argument("--topology", choices=("pair", "three"),
                       help="Use the corresponding prepared job. Defaults to three when configured.")
    args = parser.parse_args()
    from lulouchi.prepare.workspace import sync_risk
    if sync_risk(Path.cwd()):
        parser.error("Use a local case directory under ~/workspace, outside Desktop, Documents and cloud storage.")
    if args.action == "epoch":
        epoch(args.topology, args.images)
    elif args.action == "download":
        prefix(args.archive, args.images)
    elif args.action == "configure":
        configure(args)
    elif args.action == "elastic":
        elastic()
    else:
        recovery(args.topology)


if __name__ == "__main__":
    main()
