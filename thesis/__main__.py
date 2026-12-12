"""Run one original research command in a new directory."""

import argparse
import os
from pathlib import Path
import runpy
import sys

from thesis import paths

VARIANTS = {
    "compare_clusters_embedding_based_spectral": ("master", "local-sum"),
    "remove_foods_from_embeddings": ("master", "local-averaged", "addition"),
}


def catalog():
    scripts = {}
    for file in sorted((paths.ROOT / "scripts").glob("*/*.py")):
        if file.stem in scripts:
            raise ValueError(f"Ambiguous program {file.stem}")
        scripts[file.stem] = file
    return scripts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available program names")
    parser.add_argument("--run-id", help="Name a new run, failing if it already exists")
    parser.add_argument("--from-run", help="Prefer outputs from this previous run")
    parser.add_argument("--variant", default="master", help="Select a documented input family")
    parser.add_argument("program", nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Original program arguments")
    opts = parser.parse_args()
    programs = catalog()
    if opts.list:
        for name, file in programs.items():
            variants = ", ".join(VARIANTS.get(name, ()))
            print(f"{file.parent.name:16} {name}" + (f"  [{variants}]" if variants else ""))
        return
    if opts.program not in programs:
        parser.error("Choose a program from python -m thesis --list")
    allowed = VARIANTS.get(opts.program, ("master",))
    if opts.variant not in allowed:
        parser.error(f"{opts.program} supports {', '.join(allowed)}")
    file = programs[opts.program]
    if opts.program == "find_optimal_k" and opts.arguments:
        opts.arguments[0] = str(Path(opts.arguments[0]).expanduser().resolve())
    try:
        run = paths.start_run(opts.program, name=opts.run_id, previous=opts.from_run,
                              variant=opts.variant, arguments=opts.arguments)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # PyCaret, CatBoost and plotting libraries may create relative side files.
    os.chdir(run)
    sys.argv = [str(file), *opts.arguments]
    runpy.run_path(str(file), run_name="__main__")


if __name__ == "__main__":
    main()
