"""Deterministic sequence-identity and backbone-TM diversity clustering.

Prevents mode collapse by grouping near-identical designed sequences or
redundant backbones before expensive folding or final wet-lab candidate
selection. Stdlib + numpy only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .saturation.evaluate import _ca_coords, _kabsch_rmsd, _tm_score_from_dists
from .structure import load_structure


def sequence_identity(seq_a: str, seq_b: str) -> float:
    """Deterministic sequence identity in [0, 1].

    Uses exact positional identity when lengths match, or best-offset ungapped
    alignment normalized by ``max(len(a), len(b))`` when lengths differ.
    """
    a = "".join(seq_a.split()).upper()
    b = "".join(seq_b.split()).upper()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == lb:
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / la
    short, long_ = (a, b) if la < lb else (b, a)
    best = 0
    ls, ll = len(short), len(long_)
    for offset in range(ll - ls + 1):
        m = sum(1 for i in range(ls) if short[i] == long_[offset + i])
        if m > best:
            best = m
    return best / ll


def _extract_score(rec: dict, score_key: str | None) -> float | None:
    if not score_key:
        return None
    val = rec.get(score_key)
    if val is None and isinstance(rec.get("metrics"), dict):
        val = rec["metrics"].get(score_key)
    try:
        f = float(val)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def cluster_sequences(
    records: list[dict[str, Any]],
    *,
    identity_threshold: float = 0.85,
    score_key: str | None = None,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Greedy deterministic sequence-identity clustering (CD-HIT style).

    Sorts records by ``score_key`` (if supplied) so the highest-scoring member
    becomes each cluster's representative, then assigns subsequent sequences to
    the first cluster whose representative has ``identity >= identity_threshold``.
    """
    if not 0.0 < identity_threshold <= 1.0:
        raise ValueError("identity_threshold must be in (0, 1]")

    indexed = list(enumerate(records))
    if score_key:
        def _sort_key(item: tuple[int, dict]) -> tuple:
            idx, rec = item
            sc = _extract_score(rec, score_key)
            if sc is None:
                return (1, 0.0, idx)
            return (0, -sc if higher_is_better else sc, idx)
        indexed.sort(key=_sort_key)

    clusters: list[dict[str, Any]] = []
    for _idx, rec in indexed:
        seq = "".join(str(rec.get("sequence") or rec.get("seq") or "").split()).upper()
        did = str(rec.get("design_id") or rec.get("id") or "")
        assigned = False
        for cl in clusters:
            ident = sequence_identity(seq, cl["_rep_seq"])
            if ident >= identity_threshold:
                cl["members"].append({"design_id": did, "identity": round(ident, 4)})
                assigned = True
                break
        if not assigned:
            clusters.append({
                "cluster_id": f"seq_cluster_{len(clusters) + 1:03d}",
                "representative": rec,
                "_rep_seq": seq,
                "members": [{"design_id": did, "identity": 1.0}],
            })

    representatives = [cl["representative"] for cl in clusters]
    clean_clusters = [
        {
            "cluster_id": cl["cluster_id"],
            "representative_id": str(
                cl["representative"].get("design_id") or cl["representative"].get("id") or ""
            ),
            "size": len(cl["members"]),
            "members": cl["members"],
        }
        for cl in clusters
    ]
    return {
        "n_input": len(records),
        "n_clusters": len(clusters),
        "identity_threshold": identity_threshold,
        "representatives": representatives,
        "clusters": clean_clusters,
    }


def pairwise_backbone_tm(
    path_a: str | Path,
    path_b: str | Path,
    *,
    protein_chain: str | None = None,
) -> float:
    """Compute Kabsch-aligned CA TM-score approximation between two PDB/mmCIF backbones."""
    st_a = load_structure(path_a)
    st_b = load_structure(path_b)
    ch_a = protein_chain or (st_a.protein_chains() or ("",))[0]
    ch_b = protein_chain or (st_b.protein_chains() or ("",))[0]
    ca_a = _ca_coords(st_a, ch_a)
    ca_b = _ca_coords(st_b, ch_b)
    shared = sorted(set(ca_a) & set(ca_b))
    if not shared:
        return 0.0
    P = np.asarray([ca_a[r] for r in shared], dtype=float)
    Q = np.asarray([ca_b[r] for r in shared], dtype=float)
    _rmsd, dists = _kabsch_rmsd(P, Q)
    return _tm_score_from_dists(dists)


def cluster_backbones(
    records: list[dict[str, Any]],
    *,
    tm_threshold: float = 0.80,
    protein_chain: str | None = None,
    score_key: str | None = None,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Greedy deterministic backbone-TM clustering on CA coordinates."""
    if not 0.0 < tm_threshold <= 1.0:
        raise ValueError("tm_threshold must be in (0, 1]")

    indexed = list(enumerate(records))
    if score_key:
        def _sort_key(item: tuple[int, dict]) -> tuple:
            idx, rec = item
            sc = _extract_score(rec, score_key)
            if sc is None:
                return (1, 0.0, idx)
            return (0, -sc if higher_is_better else sc, idx)
        indexed.sort(key=_sort_key)

    clusters: list[dict[str, Any]] = []
    for _idx, rec in indexed:
        spath = str(rec.get("structure_path") or rec.get("cif") or rec.get("pdb") or "").strip()
        did = str(rec.get("design_id") or rec.get("id") or "")
        if not spath or not Path(spath).is_file():
            continue
        assigned = False
        for cl in clusters:
            tm = pairwise_backbone_tm(spath, cl["_rep_path"], protein_chain=protein_chain)
            if tm >= tm_threshold:
                cl["members"].append({"design_id": did, "tm_score": round(tm, 4)})
                assigned = True
                break
        if not assigned:
            clusters.append({
                "cluster_id": f"struct_cluster_{len(clusters) + 1:03d}",
                "representative": rec,
                "_rep_path": spath,
                "members": [{"design_id": did, "tm_score": 1.0}],
            })

    representatives = [cl["representative"] for cl in clusters]
    clean_clusters = [
        {
            "cluster_id": cl["cluster_id"],
            "representative_id": str(
                cl["representative"].get("design_id") or cl["representative"].get("id") or ""
            ),
            "size": len(cl["members"]),
            "members": cl["members"],
        }
        for cl in clusters
    ]
    return {
        "n_input": len(records),
        "n_clusters": len(clusters),
        "tm_threshold": tm_threshold,
        "representatives": representatives,
        "clusters": clean_clusters,
    }
