"""Structure parsing: mmCIF to arrays, residues, and AF3 token mapping."""

from __future__ import annotations

from .cif import Residue, Structure, parse_cif

__all__ = ["Residue", "Structure", "parse_cif"]
