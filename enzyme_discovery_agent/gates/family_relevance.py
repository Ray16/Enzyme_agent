"""Fold-family relevance budgeting for pre-evaluation screening.

Ortholog collapse alone (one representative per gene) leaves the evaluation set
spread evenly across fold families — so a large family whose native reactions do
NOT resemble the target consumes as much evaluation budget as the on-target
families, and can crowd them out.  This module regroups the gene representatives
by their FOLD family and spends a bounded evaluation budget by GROUNDED relevance:

  - direction vs the target reaction (a member that natively runs the opposite
    direction — formation vs cleavage — is a grounded dead end), and
  - how closely the fold's members' native substrates resemble the target
    (functional-group overlap, from the family-reaction survey).

Every fold keeps a floor of representatives (breadth is never dropped — an
off-target family still appears, as a documented negative control); extra depth
flows to the folds whose members most resemble the target.

Answer-agnostic by construction: folds come from the DISCOVERED candidates' own
InterPro annotations and relevance is measured against the run's OWN target, so
nothing here encodes an answer.  It also PERSISTS the grounded family landscape
(family_landscape.json) so the picture exists for every run and downstream stages.
"""

from __future__ import annotations

import json
import hashlib
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from enzyme_discovery_agent import config
from enzyme_discovery_agent.tools.family_reactions import (
    _LIST_PAGE_MAX,
    _reviewed_member_count,
    _seed_fold_ids,
    _target_profile_for_run,
    classify_member_reaction,
)
from enzyme_discovery_agent.tools.mechanism_families import (
    _GENERIC_FAMILY_TOKENS,
    _family_search_tokens,
)
from enzyme_discovery_agent.run_layout import run_file

logger = logging.getLogger("enzyme_agent")


def _survey_source_signature():
    """Capture source versions once when this controller imports the module."""
    project = Path(__file__).resolve().parents[1]
    files = (Path(__file__).resolve(), project / "tools" / "family_reactions.py",
             project / "tools" / "substrate.py", project / "tools" / "chemistry.py",
             project / "chemistry" / "reactions.py", project / "models" / "target_reasoning.py",
             project / "chemistry" / "fit.py", project / "chemistry" / "accommodation.py",
             project / "models" / "target_profile.py", project / "models" / "claim_validation.py")
    try:
        return hashlib.sha256(b"family-survey-cache-v2\0" + b"\0".join(p.read_bytes() for p in files)).hexdigest()
    except OSError:
        return None


_SURVEY_SOURCE_SIGNATURE = _survey_source_signature()

# Reaction direction relative to the target, ranked from most to least worth
# pursuing.  "opposite" (a cleavage fold for a formation target, or vice versa)
# is the one grounded dead end and is never given depth beyond the floor.
_DIR_RANK = {"same": 0, "unknown": 1, "unrelated": 2, "opposite": 3}
_OPPOSITE_RANK = _DIR_RANK["opposite"]


# ---------------------------------------------------------------------------
# Pure allocation (offline-testable — no network)
# ---------------------------------------------------------------------------

def allocate_evaluation_budget(
    folds: list[dict], budget: int, floor: int, cap: int,
    stopped: set[str] | None = None,
    learning_priority: dict | None = None,
) -> dict[str, int]:
    """Return {fold_id: n_to_evaluate} spending ``budget`` by relevance.

    ``folds`` items: ``{"fold_id": str, "n_members": int, "dir_rank": int,
    "fg_max": float|None}``.  Every fold first gets ``min(floor, n_members)``
    (breadth — never dropped).  The remaining budget is then handed out in
    relevance order (best direction first, then higher functional-group
    resemblance) up to ``min(cap, n_members)`` per fold; a fold whose native
    reactions run OPPOSITE to the target never rises above its floor.  Pure and
    deterministic (ties broken by fold_id) so it can be unit-tested offline.

    ``stopped`` is the set of fold_ids the AGENT has judged not worth pursuing
    (e.g. native substrate unlike the target).  A stopped fold gets ZERO — its
    floor is waived — so the agent's reasoned decision overrides the breadth
    default rather than the framework forcing coverage of an off-target fold.
    The deterministic allocation still governs every fold the agent did not stop,
    so this is an override layer, not a replacement.
    """
    stopped = stopped or set()
    targets: dict[str, int] = {}
    for f in folds:
        # Agent-stopped folds are waived from the breadth floor entirely.
        targets[f["fold_id"]] = 0 if f["fold_id"] in stopped else min(floor, f["n_members"])

    remaining = budget - sum(targets.values())
    if remaining <= 0:
        return targets

    # Eligible for extra depth: any non-opposite, non-stopped fold with room to
    # grow.  Order by direction (same > unknown > unrelated), then substrate
    # resemblance (fg_max desc), then fold_id for determinism.
    learning_priority = learning_priority or {}
    eligible = [
        f for f in folds
        if f["fold_id"] not in stopped
        and f["dir_rank"] < _OPPOSITE_RANK
        and learning_priority.get(f["fold_id"], (1, 0))[0] < 2
        and min(cap, f["n_members"]) > targets[f["fold_id"]]
    ]
    eligible.sort(key=lambda f: (
        learning_priority.get(f["fold_id"], (1, 0)),
        f["dir_rank"],
        -(f["fg_max"] if f.get("fg_max") is not None else -1.0),
        f["fold_id"],
    ))

    for f in eligible:
        if remaining <= 0:
            break
        room = min(cap, f["n_members"]) - targets[f["fold_id"]]
        grant = min(room, remaining)
        targets[f["fold_id"]] += grant
        remaining -= grant
    return targets


# ---------------------------------------------------------------------------
# Fold resolution + relevance (network)
# ---------------------------------------------------------------------------

def _interpro_ids(acc: str, meta: dict) -> list[str]:
    """InterPro ids for a representative — from cached metadata if present, else
    a single UniProt lookup.  Never raises; degrades to an empty list."""
    ids = meta.get("interpro_ids")
    if ids:
        return list(ids)
    try:
        return _seed_fold_ids(acc)
    except Exception as e:  # noqa: BLE001 - a failed lookup must not crash screening
        logger.debug("Fold id lookup failed for %s: %s", acc, e)
        return []


def _most_relevant_fold(interpro_ids: list[str], count_cache: dict[str, int]) -> str | None:
    """Pick the most RELEVANT surveyable fold for a member: the entry with the
    BROADEST reviewed coverage that is still surveyable.

    A gene carries several InterPro entries at different granularities (a whole
    catalytic family, a single accessory domain, a conserved site).  Choosing the
    FEWEST-member entry — the old behaviour — collapses onto a narrow accessory
    entry and misses the functionally-related members that share the catalytic
    FAMILY (e.g. a family's substrate-diverse members are simply absent from a
    3-member sub-domain).  Instead pick the entry with the LARGEST reviewed count
    that is still below a full page: the coarse whole-superfamily entries saturate
    at ``_LIST_PAGE_MAX`` (``_reviewed_member_count`` returns the sentinel) and are
    excluded, so the winner is the broadest grouping that is still a coherent,
    surveyable family — the one whose members actually cover the target's
    substrate range.  Member counts are cached across candidates."""
    best: str | None = None
    best_count = None
    for fid in interpro_ids:
        c = count_cache.get(fid)
        if c is None:
            try:
                c = _reviewed_member_count(fid)
            except Exception as e:  # noqa: BLE001
                logger.debug("Member count failed for %s: %s", fid, e)
                c = 0
            count_cache[fid] = c
        if 1 <= c < _LIST_PAGE_MAX and (best_count is None or c > best_count):
            best, best_count = fid, c
    return best


# InterPro entry types that name a coherent FUNCTIONAL grouping worth surveying.
# A homologous_superfamily is a coarse structural bin (it pools unrelated
# functions); conserved/active/binding sites, repeats and PTMs are sub-features,
# not families.  Keeping only family/domain avoids resolving a mechanism family
# onto a structural fold shared by unrelated proteins.
_SURVEYABLE_ENTRY_TYPES = frozenset({"family", "domain"})


def _is_enzyme_head(word: str) -> bool:
    """Whether a word is a functional-enzyme head noun, by the universal ``-ase``
    class suffix (e.g. the last word of a two-word enzyme name).  A suffix rule,
    not an enumerated list, so no enzyme class is named and nothing target-
    specific is encoded."""
    return len(word) >= 5 and word.lower().endswith("ase")


def _is_gene_token(word: str) -> bool:
    """Whether a word looks like a specific gene/protein symbol worth querying
    directly: mixed-case with an internal capital after the first letter (the
    usual gene-symbol shape).  Excludes all-caps tokens and roman numerals
    (structural-rank markers such as ``II``/``III``), which are not gene names and
    otherwise resolve onto unrelated entries.  A shape rule, target-agnostic."""
    if len(word) < 3 or word.isupper():
        return False
    return bool(re.search(r"[a-z]", word) and re.search(r"[A-Z]", word[1:]))


def _distinctive_family_queries(fam: dict) -> list[str]:
    """Clean, discriminating InterPro query strings mined from a family's OWN
    model-written label, descriptors and literature terms.

    A verbose multi-word family label resolves, under InterPro's keyword search,
    onto whatever shares its generic words rather than the functional family it
    names — so the on-target fold can be missed entirely.  The discriminating
    signal is already present in the record, just diluted; this extracts it as
    short, specific queries:

      * gene-name tokens — a CamelCase token (a lower-case run with an internal
        capital) and the parts of a slash-joined gene pair — which name a
        specific family directly, and
      * enzyme-name bigrams — a distinctive modifier immediately followed by a
        functional-enzyme head noun (a ``-ase`` word), skipping bigrams whose
        modifier is itself in the shared generic reaction/structure vocabulary
        (those carry no discriminating signal; incidental hits from them are, in
        any case, dropped by the relevance scoring in the caller).

    Answer-agnostic by construction: it names NO enzyme, family or accession, and
    hard-codes no target vocabulary; every query is derived at runtime from the
    run's own LLM-written ``mechanism_families.json`` (itself derived from the
    target chemistry, never from the answer set), and the only static vocabulary
    used is the generic stopword set the module already relies on.
    """
    texts: list[str] = [str(fam.get("name", ""))]
    texts.extend(str(d) for d in (fam.get("descriptors") or []))
    texts.extend(str(t) for t in (fam.get("literature_terms") or []))

    queries: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        q = " ".join(q.replace("-", " ").split()).strip()
        low = q.lower()
        if q and low not in seen and len(q) >= 3:
            seen.add(low)
            queries.append(q)

    for text in texts:
        if not text:
            continue
        # (a) gene-name tokens: mixed-case symbols and the parts of a
        #     slash-joined gene pair (roman numerals / all-caps excluded).
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", text):
            if _is_gene_token(tok):
                _add(tok)
        for pair in re.findall(r"\b[A-Za-z]{2,}[0-9]?/[A-Za-z]{2,}[0-9]?\b", text):
            for part in pair.split("/"):
                if _is_gene_token(part):
                    _add(part)
        # (b) enzyme-name bigram: a distinctive modifier + a -ase head noun.
        words = re.findall(r"[A-Za-z][A-Za-z0-9]*", text.replace("-", " "))
        for i in range(1, len(words)):
            if not _is_enzyme_head(words[i]):
                continue
            modifier = words[i - 1].lower()
            # The modifier must carry signal: not shared generic vocabulary and
            # not itself an enzyme-class word.
            if modifier in _GENERIC_FAMILY_TOKENS or _is_enzyme_head(modifier):
                continue
            _add(f"{words[i - 1]} {words[i]}")
    return queries


def resolve_family_folds(fam: dict, count_cache: dict[str, int], search_interpro,
                         max_folds: int = 12) -> list[str]:
    """Resolve one derived family hypothesis to the surveyable InterPro folds it
    plausibly points to — RECALL-FIRST, robustly across LLM phrasing.

    The model's family LABEL is non-deterministic: one run writes a clean
    functional label that resolves onto the right catalytic family, the next
    writes a broad structural/analogy label that resolves onto unrelated proteins
    sharing a generic word.  Resolving off the whole verbose label lets that
    phrasing luck decide whether the on-target fold is ever surveyed at all.

    So resolve by MEANING, not by luck, and broadly: pool the surveyable InterPro
    entries that the family's DISTINCTIVE queries return (gene-name tokens +
    enzyme-name bigrams from name/descriptors/literature terms — see
    :func:`_distinctive_family_queries`), keep every entry that shares at least
    one of the family's own distinctive tokens with its InterPro name, and survey
    them ALL.  Discovery is the wrong place to narrow: a fold that shares a
    distinctive token and is surveyable is a legitimate candidate, and whether it
    is really on-target is decided downstream by GROUNDED evidence (reaction
    direction + native-substrate fit), not by a keyword-match rank here.  This is
    what keeps the canonical catalytic family from being crowded out of a tight
    top-K by incidental-token variants when the model's phrasing is noisy.

    Breadth is still BOUNDED to the relevant, not the whole database: an entry is
    kept only if it (a) shares a distinctive (generic-filtered) family token,
    (b) is a family/domain entry (coarse superfamilies and sub-features dropped),
    and (c) is surveyable (reviewed membership bounded and non-saturated).  The
    result is ordered by relevance then coverage and capped at ``max_folds`` as a
    generous safety valve, not as the discovery filter.

    Falls back to the original name-first / descriptor-supplement resolution when
    nothing scores — so a family whose label carries no distinctive token still
    resolves, and the behaviour is unchanged for those cases.

    Answer-agnostic by construction: names NO specific enzyme, family or
    accession; operates only on the run's own target-derived family record and the
    module's generic stopword vocabulary.
    """
    def _surveyable(term: str) -> list[tuple[str, int, str]]:
        term = str(term or "").strip()
        if not term:
            return []
        try:
            res = search_interpro(term, max_results=20)
        except Exception:  # noqa: BLE001 - one bad term must not sink resolution
            return []
        out: list[tuple[str, int, str]] = []
        for e in (res.get("data") if isinstance(res, dict) else res) or []:
            if isinstance(res,dict) and res.get('used_query',term).casefold()!=term.casefold():
                name_tokens=set(re.findall(r'[a-z][a-z0-9]{2,}',str(e.get('name') or e.get('short_name') or '').lower()))
                if family_tokens and not family_tokens & name_tokens:
                    continue
            acc = str(e.get("accession") or e.get("id") or "")
            if not acc.upper().startswith("IPR"):
                continue
            if (e.get("type") or "").lower() not in _SURVEYABLE_ENTRY_TYPES:
                continue
            c = count_cache.get(acc)
            if c is None:
                try:
                    c = _reviewed_member_count(acc)
                except Exception:  # noqa: BLE001
                    c = 0
                count_cache[acc] = c
            if 1 < c < _LIST_PAGE_MAX:
                out.append((acc, c, str(e.get("name") or e.get("short_name") or "")))
        return out

    # --- Primary: distinctive-query pool, ranked by functional-token relevance.
    family_tokens = _family_search_tokens(fam)
    pool: dict[str, tuple[int, str]] = {}  # acc -> (reviewed_count, interpro_name)
    for query in _distinctive_family_queries(fam):
        for acc, c, name in _surveyable(query):
            pool.setdefault(acc, (c, name))
    scored: list[tuple[int, int, str]] = []  # (relevance, count, acc)
    for acc, (c, name) in pool.items():
        name_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", name.lower()))
        relevance = len(family_tokens & name_tokens)
        if relevance >= 1:
            scored.append((relevance, c, acc))
    if scored:
        # Survey every relevant, surveyable fold; order by relevance then
        # coverage so the safety cap (if ever hit) keeps the strongest.  The
        # real on/off-target decision is the downstream direction + fit filter.
        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [acc for _, _, acc in scored][:max_folds]

    # Search services can relax a query to generic words. Without a matching
    # distinctive term, their hits are unresolved leads, not this family's
    # identity. Do not silently attach an unrelated fold to the hypothesis.
    # Unrelaxed queries retain the limited fallback; relaxed, unrelated hits
    # were removed above and cannot silently substitute a different family.
    picked: dict[str, int] = {}
    for acc, c, _ in sorted(_surveyable(fam.get("name", "")), key=lambda kv: -kv[1]):
        picked.setdefault(acc, c)
    if len(picked) < max_folds:
        for descriptor in fam.get("descriptors") or []:
            for acc, c, _ in sorted(_surveyable(descriptor), key=lambda kv: -kv[1]):
                picked.setdefault(acc, c)
    return list(picked)[:max_folds]


def _family_fit_signature(run_dir):
    root = Path(run_dir)
    signature = None
    try:
        context = run_file(root, "target_context.json").read_bytes()
        reasoning = run_file(root, "target_reasoning.json").read_bytes()
        if not _SURVEY_SOURCE_SIGNATURE:
            raise ValueError("Survey source signature unavailable")
        material = context + b"\0" + reasoning + b"\0" + _SURVEY_SOURCE_SIGNATURE.encode()
        material += json.dumps({"include_trembl": config.FAMILY_INCLUDE_TREMBL,
                                "representatives": config.MAX_REPRESENTATIVES_PER_FAMILY},
                               sort_keys=True).encode()
        signature = hashlib.sha256(material).hexdigest()
    except (OSError, TypeError, ValueError):
        pass
    return signature


def remember_family_fit(run_dir, fold_id, val):
    """Reuse a successful same-run survey in later screening allocation.

    Call only with the numeric fit from a successful survey. Unknown values and
    unavailable target/source identities do not become persistent cache entries.
    """
    from enzyme_discovery_agent.state_store import atomic_write_json, state_lock
    cache_path = Path(run_dir) / "agent_state" / "family_fg_run_cache.json"
    signature = _family_fit_signature(run_dir)
    if (signature and isinstance(val, (int, float)) and not isinstance(val, bool)
            and math.isfinite(val) and 0 <= val <= 1):
        try:
            with state_lock(cache_path):
                try:
                    payload = json.loads(cache_path.read_text())
                    if not isinstance(payload, dict):
                        payload = {}
                except (OSError, ValueError):
                    payload = {}
                entries = payload.setdefault("entries", {})
                if isinstance(entries, dict):
                    entries[fold_id] = {"value": val, "signature": signature, "created_at": time.time()}
                    atomic_write_json(cache_path, payload)
        except (OSError, ValueError, TypeError):
            logger.debug("Could not checkpoint run-scoped family survey cache")


def _fold_fg_max(run_dir: Path, fold_id: str, fg_cache: dict[str, float | None]) -> float | None:
    """Max functional-group resemblance of a fold's members to the target, via
    the family-reaction survey (cached per fold).  None when unavailable."""
    if fold_id in fg_cache:
        return fg_cache[fold_id]
    # The gate can revisit a fold many times during a run. Reuse only a recent,
    # successful numeric result from this same run and exact target/source code;
    # no historical campaign data or failed lookups enter the cache.
    from enzyme_discovery_agent.state_store import atomic_write_json, state_lock
    root = Path(run_dir)
    cache_path = root / "agent_state" / "family_fg_run_cache.json"
    signature = _family_fit_signature(root)
    if signature:
        try:
            with state_lock(cache_path):
                payload = json.loads(cache_path.read_text())
                item = (payload.get("entries") or {}).get(fold_id) or {}
                cached = item.get("value")
                age = time.time() - float(item.get("created_at", 0))
                if (item.get("signature") == signature and 0 <= age < 1800
                        and isinstance(cached, (int, float)) and not isinstance(cached, bool)
                        and math.isfinite(cached) and 0 <= cached <= 1):
                    fg_cache[fold_id] = float(cached)
                    return float(cached)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    val: float | None = None
    try:
        from enzyme_discovery_agent.tools.family_reactions import survey_family_reactions
        res = survey_family_reactions(run_dir=run_dir, interpro_id=fold_id)
        if res.get("status") == "success":
            fg = ((res.get("data") or {}).get("family_reaction_profile") or {}).get(
                "functional_group_similarity")
            if fg:
                val = fg.get("max")
    except Exception as e:  # noqa: BLE001
        logger.debug("Fold fg survey failed for %s: %s", fold_id, e)
    remember_family_fit(run_dir, fold_id, val)
    fg_cache[fold_id] = val
    return val


def collect_survey_folds(
    run_dir: Path,
    derived_families: list[dict] | None,
    count_cache: dict[str, int],
    fold_cache: dict[str, str | None] | None = None,
    max_genes: int = 150,
    max_folds: int = 120,
) -> list[dict]:
    """Return the InterPro folds worth surveying, from BOTH sources.

    (A) Each derived mechanism family resolved to a fold via ``search_interpro``
        — covers a relevant family even before any candidate is discovered in it.
    (B) The most-specific fold of every DISTINCT gene in the discovered-candidate
        pool — so a discovered-but-unscreened family (a highly target-like ligase
        that never got screened) is surveyed rather than missed.

    Returns de-duplicated folds interleaved across candidate evidence and each
    resolved hypothesis before applying the total limit. ``fold_cache`` and
    ``count_cache`` persist
    across gate firings so re-runs only resolve NEW accessions."""
    from enzyme_discovery_agent.models.candidate_registry import load_candidate_registry

    fold_cache = fold_cache if fold_cache is not None else {}
    ordered: list[dict] = []
    seen: set[str] = set()

    from enzyme_discovery_agent.models.family_hypothesis import normalize_family_hypothesis

    def _add(fid, source, hypothesis: dict | None = None):
        if fid and str(fid).upper().startswith("IPR") and fid in seen:
            if hypothesis:
                existing = next((item for item in ordered if item["fold_id"] == fid), None)
                if existing is not None:
                    normalized = normalize_family_hypothesis(hypothesis)
                    existing.setdefault("derived_family_hypothesis", normalized)
                    hypotheses = existing.setdefault("derived_family_hypotheses", [])
                    if normalized not in hypotheses:
                        hypotheses.append(normalized)
            return
        if fid and str(fid).upper().startswith("IPR"):
            seen.add(fid)
            item = {"fold_id": fid, "source": source}
            if hypothesis:
                item["derived_family_hypothesis"] = normalize_family_hypothesis(hypothesis)
                item["derived_family_hypotheses"] = [item["derived_family_hypothesis"]]
            ordered.append(item)

    # Candidate annotations provide a complementary grounded source. A large
    # sequence tail must not consume the annotation-fetch bound before other
    # retrieved groups receive any attention.
    reg = load_candidate_registry(run_dir).get("candidates", {})
    genes_seen: set[str] = set()
    accs: list[str] = []
    for _key, v in reg.items():
        if not isinstance(v, dict):
            continue
        if "rejected" in {s.get("status") for s in v.get("statuses", [])}:
            continue
        acc = v.get("accession")
        if not acc:
            continue
        meta = v.get("metadata", {})
        gene = (meta.get("gene_names") or [None])[0] or acc
        if gene in genes_seen:
            continue
        genes_seen.add(gene)
        accs.append(acc)
    from enzyme_discovery_agent.models.rolling import diversify_evaluation_batch
    accs = diversify_evaluation_batch(reg, accs, max_genes)

    def _fold_of(acc):
        if acc in fold_cache:
            return fold_cache[acc]
        meta = (reg.get(acc) or {}).get("metadata") or {}
        cached = meta.get("screening_annotation") or {}
        annotation = {**cached, **meta}
        fold = meta.get("screening_family_id") or _most_relevant_fold(
            _interpro_ids(acc, annotation), count_cache)
        fold_cache[acc] = fold
        return fold

    discovered_folds = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for acc, fid in zip(accs, pool.map(_fold_of, accs)):
            if fid and fid not in discovered_folds:
                discovered_folds.append(fid)

    # (A, second) derived mechanism families -> InterPro folds, to cover a family
    # with no discovered candidate yet.  Resolve each family to its BROADEST
    # surveyable functional entries (per-descriptor, superfamily-filtered) and
    # survey SEVERAL, so a single noisy fold-keyword resolution cannot lose the
    # family whose members carry the target chemistry.
    from enzyme_discovery_agent.tools.database import search_interpro
    sources = [(discovered_folds, "discovered", None)]
    for fam in derived_families or []:
        try:
            folds = resolve_family_folds(fam, count_cache, search_interpro)
            sources.append((folds, f"derived:{fam.get('name','')[:40]}", fam))
        except Exception as e:  # noqa: BLE001 - one outage must not hide later hypotheses
            logger.debug("derived-family InterPro resolution failed: %s", e)
    # Take one result from each source before deepening any source. Applying the
    # cap after flattening let a broad hypothesis occupy the whole first batch.
    for depth in range(max((len(folds) for folds, _, _ in sources), default=0)):
        for folds, source, hypothesis in sources:
            if depth < len(folds):
                _add(folds[depth], source, hypothesis=hypothesis)

    return ordered[:max_folds]


def _candidate_direction(meta: dict, target_dir: str | None, target_bonds: set[str]) -> str:
    """Grounded reaction-direction of a representative vs the target (offline)."""
    cats = meta.get("catalytic_activities") or []
    native = cats[0] if cats else ""
    facts = classify_member_reaction(
        meta.get("ec_numbers") or [], native, target_dir, target_bonds,
    )
    return facts["direction_vs_target"]


def build_relevance_and_allocate(
    run_dir: Path,
    reps: list[tuple[str, dict]],
    budget: int | None = None,
    floor: int | None = None,
    cap: int | None = None,
    workers: int = 4,
    protected: set[str] | None = None,
) -> tuple[set[str], list[dict]]:
    """Group gene representatives by fold, spend the evaluation budget by
    relevance, and persist the grounded family landscape.

    ``reps`` are ``(accession, metadata)`` for the gene representatives (metadata
    should carry ``ec_numbers``, ``catalytic_activities``, ``interpro_ids`` and
    ``seq_length`` when available).  Returns ``(selected_accessions, landscape)``
    — the accessions to evaluate and the per-fold landscape (also written to
    ``family_landscape.json``).  Degrades gracefully: any representative whose
    fold cannot be resolved becomes its own singleton fold, so it is still
    evaluated (never silently dropped).

    ``protected`` accessions are ALWAYS selected for evaluation regardless of any
    fold-level stop verdict.  A fold ``stop`` is a BREADTH decision (do not expand
    into orthologs of a fold the agent judged off-target); it must not silently
    delete a specific enzyme the reading step surfaced by name.  Without this, a
    named candidate that happens to be the sole representative of a stopped fold is
    dropped before evaluation on the strength of the fold's generic annotation,
    never on its own evidence."""
    protected = protected or set()
    from enzyme_discovery_agent.models.family_decisions import paused_folds
    from enzyme_discovery_agent.models.rolling import work_deferred
    paused = paused_folds(run_dir)
    reps = [(acc, metadata) for acc, metadata in reps if acc in protected or not work_deferred(metadata, paused)]
    budget = config.FAMILY_EVAL_BUDGET if budget is None else budget
    floor = config.FAMILY_EVAL_FLOOR_PER_FOLD if floor is None else floor
    cap = config.FAMILY_EVAL_MAX_PER_FOLD if cap is None else cap
    if not reps:
        return set(), []

    target_dir, target_bonds = _target_profile_for_run(run_dir)

    # 1. Resolve each representative to its most specific fold (member-count
    #    cache shared across candidates keeps this cheap).
    count_cache: dict[str, int] = {}

    def _resolve(acc_meta):
        acc, meta = acc_meta
        fold = _most_relevant_fold(_interpro_ids(acc, meta), count_cache)
        return acc, fold or f"unresolved:{acc}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        resolved = dict(pool.map(_resolve, reps))

    meta_by_acc = {acc: meta for acc, meta in reps}

    # 2. Group by fold and compute the per-member direction (offline).
    fold_members: dict[str, list[str]] = {}
    dir_by_acc: dict[str, str] = {}
    for acc, meta in reps:
        fold_members.setdefault(resolved[acc], []).append(acc)
        dir_by_acc[acc] = _candidate_direction(meta, target_dir, target_bonds)

    # 3. Per-fold relevance: best (min-rank) direction among members, and the
    #    fold's substrate resemblance from the survey (skipped for opposite
    #    folds — a grounded dead end — and for unresolved singletons).
    fg_cache: dict[str, float | None] = {}
    folds: list[dict] = []
    for fold_id, members in fold_members.items():
        dir_rank = min(_DIR_RANK.get(dir_by_acc[a], 1) for a in members)
        fg_max = None
        fit_basis = "unavailable"
        if dir_rank < _OPPOSITE_RANK and not fold_id.startswith("unresolved:"):
            # Reuse actual member-level survey facts already attached to this
            # run. Re-surveying a whole family just to select these same members
            # adds latency without improving their measured fit.
            known_fit = [meta_by_acc[a].get("survey_functional_group_similarity") for a in members]
            known_fit = [v for v in known_fit if isinstance(v, (int, float))
                         and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1]
            if known_fit:
                fg_max, fit_basis = max(known_fit), "registered_member_surveys"
            else:
                fg_max = _fold_fg_max(run_dir, fold_id, fg_cache)
                fit_basis = "family_survey" if fg_max is not None else "unavailable"
        folds.append({
            "fold_id": fold_id,
            "members": members,
            "n_members": len(members),
            "dir_rank": dir_rank,
            "fg_max": fg_max,
            "fit_basis": fit_basis,
        })

    # 4. Allocate the budget, then pick the best representatives within each fold.
    #    Honour the agent's expand/stop decisions: a fold the agent judged not
    #    worth pursuing is waived from the breadth floor (gets zero), so its
    #    reasoning overrides the default coverage instead of the framework
    #    forcing an off-target evaluation.
    from enzyme_discovery_agent.models.family_decisions import stopped_folds as _stopped_folds
    stopped = _stopped_folds(run_dir)
    from enzyme_discovery_agent.models.family_decisions import paused_folds
    paused = paused_folds(run_dir) | stopped
    if stopped:
        logger.info("Family decisions: %d fold(s) stopped by the agent", len(stopped))
    from enzyme_discovery_agent.models.family_learning import refresh_family_learning
    learning = refresh_family_learning(run_dir)
    learning_priority = {
        fid.removeprefix("ipr:"): (
            {"supported": 0, "unresolved": 1, "deprioritized": 2}[row["state"]],
            -(row["best_supported_fit"] if row["best_supported_fit"] is not None else -1),
        ) for fid, row in learning["families"].items()
    }
    targets = allocate_evaluation_budget(folds, budget, floor, cap, stopped=paused,
                                         learning_priority=learning_priority)
    from enzyme_discovery_agent.gates.ec_triage import _evidence_tier
    from enzyme_discovery_agent.models.ortholog import ortholog_key

    selected: set[str] = set()
    def member_fit_order(accession):
        # Unknown fit is an explicit uncertainty, never a measured zero. This
        # orders work only; it neither rejects nor deletes any unknown member.
        value = meta_by_acc[accession].get("substrate_fit")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return (0, -value)
        return (1, 0)

    for f in folds:
        members = sorted(
            f["members"],
            key=lambda a: (
                _evidence_tier(meta_by_acc[a]),
                member_fit_order(a),
                -(meta_by_acc[a].get("seq_length") or 0),
                a,
            ),
        )
        # Group exact known sequences; absent sequence evidence leaves each
        # accession independent for allocation. Retain all raw members in state.
        distinct: list[str] = []
        seen_ortho: set[str] = set()
        for a in members:
            key = ortholog_key(meta_by_acc[a]) or f"acc:{a}"
            if key in seen_ortho:
                continue
            seen_ortho.add(key)
            distinct.append(a)
        chosen = distinct[:targets[f["fold_id"]]]
        # A named candidate the reading step surfaced is evaluated on its own
        # merits even when its fold was stopped: the stop pruned breadth, not this
        # specific enzyme.  Force-add over the RAW members keeps the budget honest
        # (pure allocation unchanged) and never deletes a literature-named hit,
        # even one collapsed into an ortholog group above.
        forced = [a for a in members if a in protected and a not in chosen]
        f["selected"] = chosen + forced
        selected.update(f["selected"])

    # 5. Persist the landscape, ordered by relevance (best first) for the report.
    _rank_name = {0: "same", 1: "unknown", 2: "unrelated", 3: "opposite"}
    landscape = sorted(folds, key=lambda f: (
        f["dir_rank"], -(f["fg_max"] if f.get("fg_max") is not None else -1.0), f["fold_id"],
    ))
    landscape_out = [
        {
            "fold_id": f["fold_id"] if not f["fold_id"].startswith("unresolved:") else None,
            "direction_vs_target": _rank_name.get(f["dir_rank"], "unknown"),
            "functional_group_similarity_max": f["fg_max"],
            "fit_basis": f["fit_basis"],
            "n_representatives": f["n_members"],
            "n_selected_for_evaluation": len(f["selected"]),
            "agent_stopped": f["fold_id"] in stopped,
            "agent_deferred": f["fold_id"] in paused and f["fold_id"] not in stopped,
            "learned_priority": learning_priority.get(f["fold_id"]),
            "members": f["members"],
        }
        for f in landscape
    ]
    # Written to a SEPARATE file so it does not clobber the survey gate's richer
    # discovery-time family_landscape.json (native reactions + top members).
    try:
        (run_file(run_dir, 'family_budget.json')).write_text(
            json.dumps(landscape_out, indent=2) + "\n"
        )
    except OSError:
        pass

    return selected, landscape_out
