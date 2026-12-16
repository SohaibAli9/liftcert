"""Bundled lift templates (small JSON files, see README for provenance)."""

import json
from importlib.resources import files

from ..recover import LiftTemplate


def load(name: str) -> LiftTemplate:
    return LiftTemplate.from_json(json.loads((files(__package__) / name).read_text()))


def base_template_580() -> LiftTemplate:
    """8 x 20 CPM template over Z_29 recovered by liftcert from codes/580-116-10.json (@brunosag)."""
    return load("base_580_116_10_Z29.json")


def pr11408_template() -> LiftTemplate:
    """Relift over Z_30: the merged [[600,120,8]] entry (qldpc-challenge PR #11408)."""
    return load("pr11408_600_120_8_Z30.json")


def pr11409_template() -> LiftTemplate:
    """Relift over Z_31: the merged [[620,124,8]] entry (qldpc-challenge PR #11409)."""
    return load("pr11409_620_124_8_Z31.json")
