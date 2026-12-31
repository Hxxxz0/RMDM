"""Command line entry: phyrmdm <command> [options]."""

import importlib
import sys

COMMANDS = {
    "prepare": "dataset",
    "train": "train",
    "evaluate": "evaluate",
    "predict": "predict",
    "synth": "synth",
    "export": "export",
    "benchmark": "benchmark",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: phyrmdm {{{','.join(COMMANDS)}}} [options]")
        raise SystemExit(0 if argv[:1] in (["-h"], ["--help"]) else 2)
    importlib.import_module(f".{COMMANDS[argv[0]]}", __package__).main(argv[1:])
