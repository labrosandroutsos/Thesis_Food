"""Read the archive from a stable location and write only to fresh runs."""

import json
import os
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
DATA = Path(os.environ.get("THESIS_DATA_DIR", ROOT / "data")).expanduser().resolve()
ARCHIVE = Path(os.environ.get("THESIS_RESULTS_DIR", ROOT / "results" / "thesis")).expanduser().resolve()


def _run_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name):
        raise ValueError(f"Invalid run name {name!r}")
    path = RUNS / name
    if path.resolve() != path:
        raise ValueError(f"Expected a local run directory, found a symbolic link at {path}")
    return path


def start_run(program, *, name=None, previous=None, variant="master", arguments=()):
    """Reserve a unique directory. A repeated explicit name fails before any writes."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", program):
        raise ValueError(f"Invalid program name {program!r}")
    if previous and not (_run_path(previous) / "run.json").is_file():
        raise FileNotFoundError(f"Unknown input run {previous!r}")
    if RUNS.resolve() != RUNS:
        raise ValueError("The results/runs path must stay inside this checkout")
    RUNS.mkdir(parents=True, exist_ok=True)
    if name is None:
        run = Path(tempfile.mkdtemp(prefix=program + "-", dir=RUNS))
    else:
        run = _run_path(name)
        run.mkdir()
    details = dict(program=program, variant=variant, arguments=list(arguments),
                   previous=previous, data=str(DATA), archive=str(ARCHIVE))
    (run / "run.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    # Parallel workers in the original joblib loops must share the same run.
    os.environ["THESIS_ACTIVE_RUN"] = run.name
    os.environ["THESIS_INPUT_RUN"] = previous or ""
    os.environ["THESIS_VARIANT"] = variant
    print(f"Run directory: {run}", flush=True)
    return run


def _relative(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative research path, got {value!r}")
    return path


def read(value):
    """Resolve data or historical results. Prefer an explicitly selected upstream run."""
    path = _relative(value)
    if path.parts[0] == "data":
        source = DATA / path.relative_to("data")
        generated = path
    elif path.parts[:2] == ("results", "thesis"):
        generated = path.relative_to("results/thesis")
        source = ARCHIVE / generated
    else:
        raise ValueError(f"Unknown input location {value!r}")
    previous = os.environ.get("THESIS_INPUT_RUN")
    if previous:
        candidate = _run_path(previous) / generated
        # A partial output directory must never be filled in with historical files.
        if candidate.parent.is_dir():
            return str(candidate)
    return str(source)


def write(value):
    """Return a path under the active run, preserving existing string-based file I/O."""
    name = os.environ.get("THESIS_ACTIVE_RUN")
    if not name:
        raise RuntimeError("Start a run with python -m thesis or paths.start_run()")
    run = _run_path(name)
    if not (run / "run.json").is_file():
        raise RuntimeError("The active run has no run.json")
    path = run / _relative(value)
    if not path.resolve().is_relative_to(run):
        raise ValueError(f"Output outside run: {value!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # A few historical correspondence scripts concatenate directory and filename.
    return str(path) + (os.sep if str(value).endswith("/") else "")


def variant():
    return os.environ.get("THESIS_VARIANT", "master")
