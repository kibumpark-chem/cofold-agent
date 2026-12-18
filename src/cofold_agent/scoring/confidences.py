"""AF3 confidence files, read into typed arrays.

``NAME_confidences.json`` carries the token-indexed PAE matrix plus the token and
atom identity arrays; ``NAME_summary_confidences.json`` carries the scalar
scores and the chain-pair tables. Both are read here so nothing downstream
touches raw JSON.

Boltz writes the same quantities under its own names; the reader accepts the
aliases it uses so a steered run scores through the same path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..errors import InvalidInputError, NotFoundError


class SummaryConfidences(BaseModel):
    """Scalars and chain-pair tables from ``*_summary_confidences.json``."""

    model_config = ConfigDict(frozen=True)

    ptm: float | None = None
    iptm: float | None = None
    ranking_score: float | None = None
    has_clash: float | None = None
    fraction_disordered: float | None = None
    chain_ptm: tuple[float | None, ...] = ()
    chain_iptm: tuple[float | None, ...] = ()
    chain_pair_iptm: tuple[tuple[float | None, ...], ...] = ()
    chain_pair_pae_min: tuple[tuple[float | None, ...], ...] = ()

    def pair_iptm(self, first: int, second: int) -> float | None:
        try:
            return self.chain_pair_iptm[first][second]
        except (IndexError, TypeError):
            return None

    def pair_pae_min(self, first: int, second: int) -> float | None:
        try:
            return self.chain_pair_pae_min[first][second]
        except (IndexError, TypeError):
            return None


class Confidences:
    """Token-indexed PAE and the identity arrays that go with it."""

    __slots__ = (
        "pae",
        "token_chain_ids",
        "token_res_ids",
        "atom_chain_ids",
        "atom_plddts",
        "contact_probs",
        "source",
    )

    def __init__(
        self,
        pae: np.ndarray,
        token_chain_ids: tuple[str, ...],
        token_res_ids: tuple[int, ...],
        atom_chain_ids: tuple[str, ...] = (),
        atom_plddts: np.ndarray | None = None,
        contact_probs: np.ndarray | None = None,
        source: Path | None = None,
    ) -> None:
        self.pae = pae
        self.token_chain_ids = token_chain_ids
        self.token_res_ids = token_res_ids
        self.atom_chain_ids = atom_chain_ids
        self.atom_plddts = atom_plddts
        self.contact_probs = contact_probs
        self.source = source

        if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
            raise InvalidInputError(f"PAE must be a square matrix, got shape {pae.shape}")
        if len(token_chain_ids) != pae.shape[0]:
            raise InvalidInputError(
                f"PAE is {pae.shape[0]}x{pae.shape[0]} but there are {len(token_chain_ids)} tokens"
            )
        if len(token_res_ids) != len(token_chain_ids):
            raise InvalidInputError("token_chain_ids and token_res_ids have different lengths")

    @property
    def n_tokens(self) -> int:
        return self.pae.shape[0]

    @property
    def chains(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.token_chain_ids))

    def chain_mask(self, chain_id: str) -> np.ndarray:
        return np.array([c == chain_id for c in self.token_chain_ids], dtype=bool)

    def mean_plddt(self, chain_id: str | None = None) -> float | None:
        if self.atom_plddts is None or self.atom_plddts.size == 0:
            return None
        if chain_id is None:
            return float(self.atom_plddts.mean())
        mask = np.array([c == chain_id for c in self.atom_chain_ids], dtype=bool)
        if not mask.any():
            return None
        return float(self.atom_plddts[mask].mean())

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Confidences(tokens={self.n_tokens}, chains={len(self.chains)})"


def _load(path: str | Path) -> dict:
    source = Path(path)
    try:
        return json.loads(source.read_text())
    except OSError as exc:
        raise NotFoundError(f"cannot read {source}: {exc}", path=str(source)) from None
    except ValueError as exc:
        raise InvalidInputError(f"{source} is not valid JSON: {exc}", path=str(source)) from None


def _first(document: dict, *names: str):
    for name in names:
        if name in document and document[name] is not None:
            return document[name]
    return None


def read_confidences(path: str | Path, *, load_contact_probs: bool = False) -> Confidences:
    """Read ``*_confidences.json`` (AF3) or a Boltz equivalent.

    These files are large — one nine-chain model observed here is 195 MB, of
    which ``contact_probs`` is half — and nothing in the scoring path uses
    ``contact_probs``, so it is left out unless asked for. The remaining cost
    is ``json.loads`` on the rest, which is inherent to the format.
    """
    source = Path(path)
    document = _load(source)

    pae_raw = _first(document, "pae", "predicted_aligned_error")
    if pae_raw is None:
        raise InvalidInputError(
            f"{source} has no PAE matrix; the scores that filter on PAE cannot be computed "
            f"without it",
            path=str(source),
        )
    pae = np.asarray(pae_raw, dtype=np.float64)

    token_chain_ids = _first(document, "token_chain_ids")
    token_res_ids = _first(document, "token_res_ids")
    if token_chain_ids is None:
        raise InvalidInputError(
            f"{source} has no token_chain_ids, so PAE rows cannot be assigned to chains",
            path=str(source),
        )
    if token_res_ids is None:
        token_res_ids = list(range(1, len(token_chain_ids) + 1))

    plddts = _first(document, "atom_plddts", "plddt")
    contact = _first(document, "contact_probs") if load_contact_probs else None

    return Confidences(
        pae=pae,
        token_chain_ids=tuple(str(c) for c in token_chain_ids),
        token_res_ids=tuple(int(r) for r in token_res_ids),
        atom_chain_ids=tuple(str(c) for c in (_first(document, "atom_chain_ids") or ())),
        atom_plddts=np.asarray(plddts, dtype=np.float64) if plddts is not None else None,
        contact_probs=np.asarray(contact, dtype=np.float64) if contact is not None else None,
        source=source,
    )


def read_summary(path: str | Path) -> SummaryConfidences:
    """Read ``*_summary_confidences.json``."""
    document = _load(path)
    return SummaryConfidences(
        ptm=_first(document, "ptm"),
        iptm=_first(document, "iptm"),
        ranking_score=_first(document, "ranking_score"),
        has_clash=_first(document, "has_clash"),
        fraction_disordered=_first(document, "fraction_disordered"),
        chain_ptm=tuple(_first(document, "chain_ptm") or ()),
        chain_iptm=tuple(_first(document, "chain_iptm") or ()),
        chain_pair_iptm=tuple(tuple(row) for row in (_first(document, "chain_pair_iptm") or ())),
        chain_pair_pae_min=tuple(
            tuple(row) for row in (_first(document, "chain_pair_pae_min") or ())
        ),
    )
