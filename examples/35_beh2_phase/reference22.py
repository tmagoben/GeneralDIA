"""Reuse the dev22 grid reader, phase convention and electronic solver by file path."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "34_beh2_multistate"


@lru_cache
def reference(name):
    spec = spec_from_file_location("dev22_" + name, BASE / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


initial = reference("run").initial
load = reference("run").load
