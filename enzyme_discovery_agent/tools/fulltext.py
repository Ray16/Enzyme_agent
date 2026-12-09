"""Full-text acquisition: download and store PDFs / full-text XML per run.

Given papers already discovered (carrying their identifiers), fetch the actual
full text via a source-aware fallback chain and save it under the run's
``artifacts/fulltext/`` directory, alongside a ``manifest.json``.

Every fetch is VERIFIED (``%PDF`` magic for PDFs, a JATS ``<article>`` root for
XML) before it is stored -- publisher "PDF" links 403 to HTML and DOI landings
return HTML, so a resolver's ``url_for_pdf`` cannot be trusted without checking
the bytes.  Unverified responses are discarded and the chain moves on.

Chain per paper (first verified hit wins):
  arXiv id             -> arxiv.org/pdf/{id}
  bioRxiv DOI 10.1101  -> api.biorxiv.org version -> www.biorxiv.org .full.pdf
  PMCID                -> Europe PMC fullTextXML (preferred) else render PDF
  oa_pdf_url (S2/EPMC) -> try the link directly
  DOI                  -> Unpaywall best green-OA PDF
ChemRxiv is intentionally not attempted (Cloudflare-gated; not fetchable
unattended).
"""

from __future__ import annotations

import json
import threading
import hashlib
import logging
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from enzyme_discovery_agent import config
from enzyme_discovery_agent.tool_registry import tool
from enzyme_discovery_agent.tools._http import request_with_retry
from enzyme_discovery_agent.tools.literature import (
    _recover_literature_papers,
    consolidate_pool,
)
from enzyme_discovery_agent.run_layout import run_file
from enzyme_discovery_agent.state_store import atomic_write_json

logger = logging.getLogger("enzyme_agent")


def _get(url: str, timeout: int = 60) -> bytes | None:
    """GET raw bytes via the shared client (browser UA, throttle, retry, redact).

    Returns the body, or None on any HTTP/network error (so the chain falls
    through to the next source instead of raising).
    """
    if not url:
        return None
    try:
        return request_with_retry(urllib.request.Request(url), timeout=timeout)
    except Exception as e:  # noqa: BLE001 - any failure = try next source
        logger.debug("fulltext GET failed (%s): %s", url[:90], e)
        return None


# ---------------------------------------------------------------------------
# Verification (never store HTML masquerading as a paper)
# ---------------------------------------------------------------------------

def _is_pdf(content: bytes | None) -> bool:
    return bool(content) and content[:5] == b"%PDF-"


def _is_jats(content: bytes | None) -> bool:
    head = content[:4000].lower() if content else b""
    return b"<article" in head or b"<!doctype article" in head


# ---------------------------------------------------------------------------
# Text extraction (XML is free; PDF needs the optional pymupdf extra)
# ---------------------------------------------------------------------------

def _jats_to_text(xml_bytes: bytes) -> str:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return ""
    sections = []
    for xpath in (".//abstract", ".//body", ".//back"):
        for node in root.findall(xpath):
            part = re.sub(r"\s+", " ", " ".join(node.itertext())).strip()
            if part:
                sections.append(part)
    if sections:
        return "\n\n".join(sections)
    return re.sub(r"\s+", " ", " ".join(root.itertext())).strip()


def _pdf_to_text(pdf_bytes: bytes) -> str:
    try:
        import fitz  # PyMuPDF (optional 'fulltext' extra)
    except Exception:
        return ""  # store the PDF; text extraction just unavailable
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc).strip()
    except Exception as e:  # noqa: BLE001
        logger.debug("PDF text extraction failed: %s", e)
        return ""


# ---------------------------------------------------------------------------
# Per-source fetchers: return (bytes, "pdf"|"xml") or None
# ---------------------------------------------------------------------------

def _fetch_arxiv(arxiv_id: str):
    b = _get(f"https://arxiv.org/pdf/{arxiv_id}")
    return (b, "pdf") if _is_pdf(b) else None


def _fetch_biorxiv(doi: str):
    ver = None
    meta = _get(f"{config.BIORXIV_API}/details/biorxiv/"
                f"{urllib.parse.quote(doi, safe='')}", timeout=25)
    if meta:
        try:
            coll = json.loads(meta).get("collection", [])
            if coll:
                ver = coll[-1].get("version")
        except (json.JSONDecodeError, AttributeError, IndexError):
            pass
    suffix = f"v{ver}" if ver else "v1"
    b = _get(f"https://www.biorxiv.org/content/{doi}{suffix}.full.pdf")
    return (b, "pdf") if _is_pdf(b) else None


def _fetch_europepmc(pmcid: str):
    xml = _get(f"{config.EUROPEPMC_API}/{pmcid}/fullTextXML")
    if _is_jats(xml):
        return (xml, "xml")  # preferred: parseable full text
    pdf = _get(f"https://europepmc.org/articles/{pmcid}?pdf=render")
    return (pdf, "pdf") if _is_pdf(pdf) else None


def _fetch_direct_url(url: str):
    b = _get(url)
    if _is_pdf(b):
        return (b, "pdf")
    if _is_jats(b):
        return (b, "xml")
    return None


def _fetch_unpaywall(doi: str):
    meta = _get(f"{config.UNPAYWALL_API}/{urllib.parse.quote(doi, safe='')}"
                f"?email={config.CONTACT_EMAIL}", timeout=25)
    if not meta:
        return None
    try:
        data = json.loads(meta)
    except json.JSONDecodeError:
        return None
    locs = list(data.get("oa_locations") or [])
    # Prefer repository (green) copies over publisher links, which bots-403.
    locs.sort(key=lambda loc: 0 if loc.get("host_type") == "repository" else 1)
    for loc in locs:
        got = _fetch_direct_url(loc.get("url_for_pdf") or "")
        if got:
            return got
    return None


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _select_harvest_papers(ranked: list[dict], done: set, cap: int) -> list[dict]:
    """Top-``cap`` not-yet-fetched papers, in relevance-ranked order (pure).

    ``ranked`` is already ordered most-relevant-first, so this keeps the most
    relevant unfetched papers and bounds how many enter the expensive harvest
    (one LLM relevance call + download + extraction each)."""
    todo: list[dict] = []
    for paper in ranked:
        if len(todo) >= cap:
            break
        key = _fulltext_key(paper)
        if key is not None and key not in done:
            todo.append(paper)
    return todo


def _fulltext_key(paper: dict) -> str | None:
    for k in ("doi", "pmcid", "arxiv_id", "pmid"):
        v = (str(paper.get(k) or "")).strip()
        if v:
            return v.lower()
    return None


def _slug(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)[:120]


def _paper_basename(paper: dict, key: str, dest: Path, taken=()) -> str:
    """A clean, TITLE-based filename stem for a paper's artifacts.

    Titles read far better than DOI slugs in a folder listing.  Unique within
    the fulltext folder: a title collision with a different already-fetched
    paper (on disk) or an already-assigned one in ``taken`` (for a batch being
    fetched concurrently) falls back to a short key suffix.  Empty title -> the
    DOI/key slug.
    """
    title = (paper.get("title") or "").strip()
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-")[:80].strip("-")
    if not slug:
        return _slug(key)
    collides = slug in taken or any(p.exists() for p in (
        dest / f"{slug}.pdf", dest / "xml" / f"{slug}.xml", dest / "txt" / f"{slug}.txt",
    ))
    return f"{slug}__{_slug(key)[:10]}" if collides else slug


def fetch_one(paper: dict, dest: Path, basename: str | None = None) -> dict | None:
    """Run the fallback chain for one paper; save verified bytes + text.

    ``basename`` may be pre-assigned by a concurrent caller (so parallel
    downloads do not race on title-collision detection); otherwise it is derived
    here.  Returns a manifest record on success, or None if no source yielded a
    verified full text.
    """
    arxiv = (paper.get("arxiv_id") or "").strip()
    doi = (paper.get("doi") or "").strip()
    pmcid = (paper.get("pmcid") or "").strip()
    oa_url = (paper.get("oa_pdf_url") or "").strip()

    attempts = []
    if arxiv:
        attempts.append(("arxiv", lambda: _fetch_arxiv(arxiv)))
    if doi.startswith("10.1101"):
        attempts.append(("biorxiv", lambda: _fetch_biorxiv(doi)))
    if pmcid:
        attempts.append(("europepmc", lambda: _fetch_europepmc(pmcid)))
    if oa_url:
        attempts.append(("oa_url", lambda: _fetch_direct_url(oa_url)))
    if doi:
        attempts.append(("unpaywall", lambda: _fetch_unpaywall(doi)))

    key = _fulltext_key(paper)
    if key is None:
        return None

    for source, fn in attempts:
        got = fn()
        if not got:
            continue
        content, fmt = got
        # Clean layout: PDFs at the top level; XML and extracted text in their
        # own subfolders; every file named by the paper TITLE.
        base = basename or _paper_basename(paper, key, dest)
        rel_file = f"xml/{base}.xml" if fmt == "xml" else f"{base}.{fmt}"
        src_path = dest / rel_file
        src_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.write_bytes(content)
        text = _jats_to_text(content) if fmt == "xml" else _pdf_to_text(content)
        text_file = ""
        if text:
            text_file = f"txt/{base}.txt"
            text_path = dest / text_file
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(text)
        logger.info("fulltext: fetched %s via %s (%s, %d bytes, %d chars)",
                    key, source, fmt, len(content), len(text))
        return {
            "key": key,
            "title": (paper.get("title") or "")[:200],
            "doi": doi, "pmcid": pmcid, "arxiv_id": arxiv,
            "source": source, "format": fmt,
            "file": rel_file, "bytes": len(content),
            "text_file": text_file, "text_chars": len(text),
            "verified": True,
        }
    return None


@tool(
    description=(
        "Download the ACTUAL full text (PDF or full-text XML) of the top-ranked "
        "discovered papers and save it under this run's artifacts/fulltext/ "
        "folder. Tries arXiv, bioRxiv, Europe PMC, the paper's open-access link, "
        "and Unpaywall, verifying each download is a real PDF/XML (not an HTML "
        "error page). Use AFTER consolidate_literature, to read decision-relevant "
        "evidence (kinetics, mechanism, engineering) that lives in full text, not "
        "abstracts. Bounded by max_papers; skips papers already fetched."
    ),
    category="reasoning",  # not 'literature': it reads, it is not a new search
    parallel_safe=False,
    injected_params=["run_dir", "llm_client"],
    params={
        "run_dir": {"type": "string", "description": "Agent run directory (injected)."},
        "query": {
            "type": "string",
            "description": "Campaign intent used to rank which papers to fetch.",
        },
        "max_papers": {
            "type": "integer",
            "description": "Max papers to download this call (default 8).",
            "default": 8,
        },
    },
)
def fetch_full_text(query: str, run_dir: str | None = None,
                    max_papers: int = 8, llm_client=None) -> dict:
    """Fetch + store verified full text for the top-ranked discovered papers."""
    if not run_dir:
        return {"status": "error", "summary": "No run_dir available.", "data": []}

    # The model may hand max_papers back as a string ("8"); coerce so the
    # downstream slice / consolidate_pool call never sees a non-integer.
    try:
        max_papers = int(max_papers)
    except (TypeError, ValueError):
        max_papers = 8
    max_papers = max(1, max_papers)

    papers = _recover_literature_papers(run_dir)
    if not papers:
        return {
            "status": "partial",
            "summary": "No accumulated literature to fetch full text for.",
            "data": [],
            "count": 0,
            "suggestions": ["Run literature searches and consolidate first."],
        }

    ranked = consolidate_pool(query, papers, max_results=max_papers * 3)["ranked"]

    dest = Path(run_dir) / "artifacts" / "fulltext"
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    manifest: list[dict] = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            manifest = []
    done = {m.get("key") for m in manifest}

    # Relevance gate BEFORE download: a semantic rank cannot tell an enzymatic
    # transformation from a purely chemical one on the same product, nor a
    # bond-forming reaction from its reverse — so it would pull off-topic and
    # opposite-direction papers whose deposited accessions then pollute the
    # candidate pool.  Gate each paper on title+abstract first; only download
    # what passes.  Fails OPEN (keeps the paper) when no LLM is available.
    from enzyme_discovery_agent.tools.literature_extraction import is_paper_relevant

    # De-duplicate candidates by full-text key and drop already-fetched papers so
    # concurrent workers never target the same output file or re-download.
    candidates, seen_keys = [], set()
    for paper in ranked:
        key = _fulltext_key(paper)
        if key is None or key in done or key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append((key, paper))

    def _gate_and_fetch(item):
        """Relevance-gate then download ONE paper (both per-paper network/LLM
        latency, independent across papers) — runs on a worker thread."""
        key, paper = item
        if llm_client is not None:
            ok, reason = is_paper_relevant(
                paper.get("title", ""), paper.get("abstract", ""), query, llm_client)
            if not ok:
                return "gated", key, (paper.get("title") or "")[:60], reason, None
        return "fetched", key, None, None, fetch_one(paper, dest)

    # Download + gate papers CONCURRENTLY instead of one at a time.  Work in waves
    # sized to the remaining need so we stop near max_papers without downloading
    # the whole (3x) candidate pool; a full successful wave is exactly `need`, so
    # the total never overshoots max_papers and no orphan files are left.
    # Aggregation stays on this thread, so manifest/done/fetched need no lock.
    fetched, examined, gated = [], 0, 0
    i = 0
    with ThreadPoolExecutor(max_workers=config.FULLTEXT_HARVEST_WORKERS) as pool:
        while i < len(candidates) and len(fetched) < max_papers:
            wave = candidates[i:i + max(1, max_papers - len(fetched))]
            i += len(wave)
            for kind, key, title, reason, rec in pool.map(_gate_and_fetch, wave):
                if kind == "gated":
                    gated += 1
                    logger.info("fetch_full_text relevance gate dropped %s: %s",
                                title, reason)
                    continue
                examined += 1
                if rec:
                    manifest.append(rec)
                    done.add(key)
                    fetched.append(rec)

    try:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    except OSError as e:
        logger.warning("Failed to write fulltext manifest: %s", e)

    summary = (f"Downloaded full text for {len(fetched)} paper(s) "
               f"(examined {examined}, {gated} dropped as off-topic/"
               f"wrong-direction before download); {len(manifest)} total in this run.")
    return {
        "status": "success" if fetched else "partial",
        "summary": summary,
        "data": [
            {k: r[k] for k in ("title", "source", "format", "text_chars",
                               "file", "doi", "pmcid")}
            for r in fetched
        ],
        "count": len(fetched),
        "fulltext_dir": str(dest),
    }


_REFSEQ_PREFIX_RE = re.compile(r"^(?:WP|NP|YP|XP|AP|ZP)_", re.IGNORECASE)


def _resolve_embl_accession(acc: str, cap: int = 50) -> list[str]:
    """Deterministically map an EMBL/GenBank or RefSeq accession to UniProt accessions.

    Skips genome-scale deposits (hundreds of proteins) that would flood the
    registry, keeping cluster-scale deposits (tens) where the relevant enzyme
    lives.  A biosynthetic-gene-cluster accession resolves to the whole cluster
    (tens of proteins), so it must not be truncated to the resolver's default
    10, which could drop the target enzyme sitting deeper in the cluster.
    """
    acc_clean = str(acc or "").strip()
    if not acc_clean:
        return []
    is_refseq = bool(_REFSEQ_PREFIX_RE.match(acc_clean))
    queries = (
        [f"xref:refseq-{acc_clean}", f"xref:embl-{acc_clean}"]
        if is_refseq
        else [f"xref:embl-{acc_clean}", f"xref:refseq-{acc_clean}"]
    )
    if "." in acc_clean:
        base = acc_clean.split(".", 1)[0]
        queries.append(f"xref:refseq-{base}" if is_refseq else f"xref:embl-{base}")

    last_err: Exception | None = None
    any_succeeded = False
    for q in queries:
        params = {"query": q, "format": "json",
                  "size": str(cap + 1), "fields": "accession"}
        url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(params)
        try:
            raw = request_with_retry(
                urllib.request.Request(url, headers={"Accept": "application/json"}),
                timeout=20,
            )
            results = json.loads(raw.decode()).get("results", [])
            any_succeeded = True
        except Exception as e:
            logger.warning("Xref resolve UNAVAILABLE for %s (%s): %s", acc_clean, q, e)
            last_err = e
            continue
        if len(results) > cap:  # genome-scale deposit — too noisy to register
            return []
        accs = [r.get("primaryAccession") for r in results if r.get("primaryAccession")]
        if accs:
            return accs
    if not any_succeeded and last_err is not None:
        raise LookupUnavailable(str(last_err)) from last_err
    return []


# A gene symbol: one letter then alphanumerics/-/_.  Multi-word protein names
# are resolved via protein_name, never gene:.
_GENE_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{1,20}$")
# Bound on literature-NAMED enzymes resolved per run, and papers read for them.
# Leads whose identity lookup could not be COMPLETED (transport failure, not a
# negative result).  They are re-attempted once at the end of the harvest, by
# which time a transient outage or rate-limit has usually cleared.  Without this
# a network blip during harvest permanently deletes a real candidate.
_RETRYABLE_LEADS: list[dict] = []
_RETRYABLE_LOCK = threading.Lock()

_MAX_NAMED_ENZYMES = 40
_MAX_NAMED_PAPERS = 15


class LookupUnavailable(Exception):
    """A lookup could not be completed (transport/transient), as opposed to
    completing and finding nothing.

    These two outcomes must never be conflated: "the database says this enzyme
    does not exist" is a scientific finding, while "we could not reach the
    database" is a missing measurement.  Treating the second as the first
    silently deletes real candidates, and the deletion is invisible because the
    lead is simply counted as unresolved.
    """


def _uniprot_search(query: str, size: int = 5, fields: str = "accession") -> list[dict]:
    """Search UniProt.

    Returns the (possibly empty) result list on a completed query, and raises
    :class:`LookupUnavailable` when the query could not be completed, so callers
    can distinguish a true negative from a failed lookup.  Retries/backoff are
    handled by the pooled session's HTTP adapter.
    """
    params = {"query": query, "format": "json", "size": str(size), "fields": fields}
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(params)
    try:
        raw = request_with_retry(
            urllib.request.Request(url, headers={"Accept": "application/json"}),
            timeout=20,
        )
    except Exception as e:  # noqa: BLE001 - transport layer, not a result
        logger.warning("uniprot search UNAVAILABLE (%s): %s", query[:60], e)
        raise LookupUnavailable(str(e)) from e
    try:
        return json.loads(raw.decode()).get("results", [])
    except (ValueError, UnicodeDecodeError) as e:
        logger.warning("uniprot search returned unparseable body (%s): %s", query[:60], e)
        raise LookupUnavailable(f"unparseable response: {e}") from e


def _entry_gene_names(entry: dict) -> list[str]:
    out = []
    for g in entry.get("genes", []) or []:
        gn = (g.get("geneName") or {}).get("value")
        if gn:
            out.append(gn)
        for syn in g.get("synonyms", []) or []:
            if syn.get("value"):
                out.append(syn["value"])
    return out


def _entry_ecs(entry: dict) -> list[str]:
    pd = entry.get("proteinDescription") or {}
    ecs: list[str] = []
    seen: set[str] = set()
    sources = [pd.get("recommendedName") or {}]
    sources.extend(pd.get("submissionNames") or [])
    sources.extend(pd.get("alternativeNames") or [])
    for src in sources:
        if not isinstance(src, dict):
            continue
        for e in src.get("ecNumbers", []) or []:
            val = e.get("value") if isinstance(e, dict) else None
            if val and val not in seen:
                seen.add(val)
                ecs.append(val)
    return ecs


# Generic words that carry no functional signal, so they must not make two
# unrelated proteins look coherent.
_NAME_STOPWORDS = frozenset({
    "protein", "putative", "probable", "uncharacterized", "hypothetical",
    "family", "domain", "containing", "type", "chain", "subunit", "like",
    "alpha", "beta", "gamma", "delta", "component", "related",
})


def _entry_name_tokens(entry: dict) -> set:
    rec = (entry.get("proteinDescription") or {}).get("recommendedName") or {}
    full = (rec.get("fullName") or {}).get("value", "")
    return {
        t for t in re.split(r"[^A-Za-z0-9]+", full.lower())
        if len(t) >= 4 and t not in _NAME_STOPWORDS
    }


def _functionally_coherent(entries: list[dict]) -> bool:
    """Do these entries denote ONE enzyme (the same function, which may span
    several organisms), rather than unrelated proteins sharing a gene symbol?

    A symbol can be reused for functionally different proteins across taxa, so a
    name is only trustworthy without an organism when the entries carrying it
    agree on function.  Coherent = they share an EC number, or a significant
    (non-generic) protein-name token; incoherent = a symbol collision, left for
    the organism-anchored path.
    """
    if len(entries) <= 1:
        return True
    ec_sets = [set(_entry_ecs(e)) for e in entries]
    if all(ec_sets) and set.intersection(*ec_sets):
        return True
    tok_sets = [t for t in (_entry_name_tokens(e) for e in entries) if t]
    return bool(tok_sets) and bool(set.intersection(*tok_sets))


# Generic enzyme-class vocabulary across all 7 EC classes (no answer family),
# used to check whether a DB entry is an enzyme and whether its class matches
# the target reaction DIRECTION.
_FORMATION_WORDS = ("ligase", "synthetase", "synthase", "synthesis", "forming",
                    "formation", "ligation", "condensation", "amidation",
                    "carboxylase", "esterification")
_CLEAVAGE_WORDS = ("hydrolase", "hydrolysis", "hydrolyz", "peptidase", "protease",
                   "esterase", "amidase", "depolymer", "deacetylase", "glycosidase",
                   "lyase", "decarboxylase", "dehydratase", "deaminase", "cleavage")
_TRANSFER_WORDS = ("transferase", "kinase", "aminotransferase", "transaminase",
                   "methyltransferase", "acyltransferase", "glycosyltransferase",
                   "prenyltransferase", "phosphorylase", "phosphotransferase")
_REDOX_WORDS = ("oxidoreductase", "oxidase", "reductase", "dehydrogenase",
                "oxygenase", "monooxygenase", "dioxygenase", "peroxidase",
                "hydroxylase", "desaturase", "hydrogenase")
_ISOMERIZATION_WORDS = ("isomerase", "mutase", "racemase", "epimerase",
                        "tautomerase", "topoisomerase", "cycloisomerase")
_TRANSLOCATION_WORDS = ("translocase", "transporter", "atpase", "permease")
_ENZYME_CLASS_WORDS = (
    _FORMATION_WORDS + _CLEAVAGE_WORDS + _TRANSFER_WORDS
    + _REDOX_WORDS + _ISOMERIZATION_WORDS + _TRANSLOCATION_WORDS
)

_DIRECTION_RULES = {
    "formation":     ({"6"}, {"3"}, _FORMATION_WORDS, _CLEAVAGE_WORDS),
    "cleavage":      ({"3", "4"}, {"6"}, _CLEAVAGE_WORDS, _FORMATION_WORDS),
    "transfer":      ({"2"}, set(), _TRANSFER_WORDS, ()),
    "redox":         ({"1"}, set(), _REDOX_WORDS, ()),
    "isomerization": ({"5"}, set(), _ISOMERIZATION_WORDS, ()),
    "translocation": ({"7"}, set(), _TRANSLOCATION_WORDS, ()),
}


def _direction_consistent(entry: dict, direction: str | None, descriptor: str = "") -> bool:
    """Whether a candidate UniProt entry is an ENZYME whose class matches the target
    reaction DIRECTION across all 7 EC classes.

    Guards the free-text name+organism fallback below: a paper's characterisation is
    trusted over a stale/generic DB label, but only if the entry actually looks like
    an enzyme of the right direction (EC 1=redox, 2=transfer, 3/4=cleavage,
    5=isomerization, 6=formation, 7=translocation; else protein-name / paper-descriptor
    wording). An unknown target direction is permissive (only requires an enzyme).
    """
    ecs = _entry_ecs(entry)
    blob = json.dumps(entry.get("proteinDescription") or {}).lower() + " " + descriptor.lower()
    is_enzyme = bool(ecs) or any(w in blob for w in _ENZYME_CLASS_WORDS)
    if not is_enzyme:
        return False
    if not direction:
        return True
    rule = _DIRECTION_RULES.get(str(direction).lower().strip())
    if rule is None:
        return True
    good_ecs, bad_ecs, good_words, bad_words = rule
    ec1 = ecs[0].split(".")[0] if ecs else ""
    if ec1 in good_ecs:
        return True
    if ec1 in bad_ecs:
        return False
    return any(w in blob for w in good_words) and not any(w in blob for w in bad_words)


def _known_organism(organism):
    value = str(organism or "").strip()
    return "" if value.lower() in {"not specified", "not explicitly stated", "unknown", "unspecified", "n/a", "none"} else value


# Generic enzyme-class and boilerplate words that are an activity description,
# never the identifier a paper uses to name a specific enzyme.
_DESCRIPTIVE_TOKENS = {
    "amidase", "hydrolase", "esterase", "lipase", "protease", "peptidase",
    "ligase", "synthetase", "synthase", "transferase", "kinase", "oxidase",
    "reductase", "oxidoreductase", "dehydrogenase", "oxygenase", "peroxidase",
    "lyase", "decarboxylase", "dehydratase", "isomerase", "mutase", "epimerase",
    "racemase", "aminotransferase", "transaminase", "translocase",
    "enzyme", "protein", "variant", "mutant", "wild", "type", "from",
    "the", "and", "subunit", "domain", "family", "putative", "recombinant",
}


def _looks_like_identifier(token: str) -> bool:
    """True for a token shaped like a specific enzyme/clone name.

    Either it carries a digit (clone and construct names almost always do), or
    it is short with internal capitals, which is how gene-symbol-style names are
    written.  A plain lowercase word is a description, not an identifier.
    """
    bare = token.strip("()[],.;:")
    if len(bare) < 3 or bare.lower() in _DESCRIPTIVE_TOKENS:
        return False
    if any(c.isdigit() for c in bare):
        return True
    return sum(1 for c in bare if c.isupper()) >= 2 and len(bare) <= 14


def _identifier_candidates(raw: str) -> list[str]:
    """Ordered identifier guesses for a messily-written literature name.

    Extraction yields names like "Hydrolase (xyZ1234)", "esterase ABC-DE-2" or
    a clone name broken by a stray space ("XY ABC1").  Taking the leading token
    -- the previous behaviour -- searches for the DESCRIPTION ("Amidase") and
    silently misses the enzyme.  Measured on one campaign, 94% of extracted
    leads resolved to no accession at all, and names of this shape were a large
    part of it.
    """
    raw = (raw or "").strip()
    if not raw:
        return []
    out: list[str] = []

    def add(tok: str) -> None:
        tok = tok.strip("()[],.;: ")
        if tok and tok not in out:
            out.append(tok)

    # 1. a parenthesised identifier is the paper naming the specific enzyme
    for inner in re.findall(r"\(([^)]*)\)", raw):
        for tok in inner.split():
            if _looks_like_identifier(tok):
                add(tok)
    outside = re.sub(r"\([^)]*\)", " ", raw)
    # 2. a clone name split by a stray space ("XY ABC1" -> "XYABC1").  Only the
    #    rejoined whole is offered: the fragments are PARTS of one identifier,
    #    and querying a part is how a split clone name silently resolves to an
    #    unrelated protein that happens to share it.
    toks = [t.strip("()[],.;:") for t in outside.split()]
    if 2 <= len(toks) <= 3 and all(0 < len(t) <= 6 for t in toks) and any(
            any(c.isdigit() for c in t) for t in toks):
        add("".join(toks))
        return out
    # 3. identifier-looking tokens outside parentheses
    for tok in outside.split():
        if _looks_like_identifier(tok):
            add(tok)
    # A specific identifier that fails to resolve must stay unresolved.  Falling
    # back to the descriptive word ("Amidase") substitutes a generic database
    # record for the enzyme the paper named -- two different named enzymes then
    # resolve to the SAME entry, which is a wrong answer, not a weak one.
    if out:
        return out
    # 4. nothing identifier-shaped: the historical leading-token behaviour
    m = re.match(r"[A-Za-z][A-Za-z0-9_-]{1,14}", raw)
    if m:
        add(m.group(0))
    return out


def _resolve_named_enzyme(name: str, organism: str, direction: str | None = None) -> str | None:
    """Resolve an enzyme NAMED in a paper's body to a UniProt accession, using the
    stated organism as a disambiguator.

    A paper commonly names target-reaction enzymes for which it deposits no sequence
    of its own (cited analogues / prior art), or whose only DB record is unreviewed
    and generically / mis-annotated.  The deposited-accession miner is blind to these
    (no accession in the text); this recovers them by name.

    Policy, precision-first, most precise first:
      * organism stated -> organism-anchored FIELDED query (gene/protein-name);
      * still nothing -> organism-anchored FREE-TEXT query, admitting a hit past a
        stale DB label ONLY when it is an enzyme consistent with the target reaction
        DIRECTION (``_direction_consistent``) — this is what recovers a characterised
        enzyme annotated generically (e.g. a synthetase recorded as a generic ligase);
      * organism absent -> retain the paper-scoped lead until an independent
        source links its name to a taxon or deposited sequence.
    The paper's characterisation is trusted over the DB label, but the direction gate
    keeps a same-symbol unrelated protein out.  Returns an accession or None.
    """
    raw = (name or "").strip()
    organism = _known_organism(organism)
    if not raw or not organism:
        return None
    # The full string stays the direction hint for the consistency gate, while
    # each identifier guess is tried in turn as the DB query.
    descriptor = raw
    for symbol in _identifier_candidates(raw) or [raw]:
        hit = _resolve_symbol(symbol, descriptor, organism, direction)
        if hit:
            return hit
    return None


def _resolve_symbol(symbol: str, descriptor: str, organism: str,
                    direction: str | None) -> str | None:
    """Resolve ONE identifier guess against UniProt (see _resolve_named_enzyme)."""
    is_gene = bool(_GENE_TOKEN_RE.match(symbol))
    esc = symbol.replace('"', " ")
    name_clause = f'(gene:{symbol} OR protein_name:"{esc}")' if is_gene else f'protein_name:"{esc}"'
    _flds = "accession,protein_name,ec,gene_names,reviewed,sequence,organism_name"

    if organism:
        org = organism.replace('"', " ").strip()
        hits = _uniprot_search(f'{name_clause} AND organism_name:"{org}"', size=5, fields=_flds)
        if hits:
            sequences = {e["sequence"]["value"] for e in hits if (e.get("sequence") or {}).get("value")}
            if len(hits) >= 5 or len(sequences) > 1:
                return None
            hits.sort(key=lambda e: 0 if "swiss-prot" in str(e.get("entryType", "")).lower() else 1)
            return hits[0].get("primaryAccession")
        # Free-text organism-anchored fallback (direction-gated): recovers a named
        # enzyme whose only record is unreviewed / mis-annotated and so misses the
        # fielded query above.
        for e in _uniprot_search(f'{symbol} AND organism_name:"{org}"', size=5, fields=_flds):
            if _direction_consistent(e, direction, descriptor):
                return e.get("primaryAccession")
        # A failed organism-anchored lookup is an unresolved identity. Dropping
        # the organism can substitute an unrelated protein with the same symbol.
        return None

    # Even one reviewed hit can be an unrelated enzyme sharing this symbol.
    # A paper-scoped name without taxon is not sufficient identity evidence.
    return None


def _resolve_named_enzyme_ncbi(name: str, organism: str = "") -> dict | None:
    """Resolve a paper-named enzyme to a DEPOSITED sequence outside UniProt.

    Recently characterised and metagenome-derived enzymes are routinely
    deposited in GenBank only, and acquire no UniProt entry -- so neither the
    name resolver nor the EMBL cross-reference resolver can see them.  Such an
    enzyme can be named in a paper, found by the harvest, and still never
    become a candidate.  This is the fallback that makes it reachable.

    Returns a record with the sequence, or None.  Prefers a record whose
    definition line repeats the queried name over one NCBI merely indexed under
    it; the distinction is carried through as ``identity_confirmed`` so a
    weaker identity is never silently presented as a confirmed one.
    """
    from enzyme_discovery_agent.tools.database import search_ncbi_protein

    raw = (name or "").strip()
    records: list[dict] = []
    for cand in _identifier_candidates(raw) or [raw]:
        if len(re.sub(r"[^A-Za-z0-9]", "", cand)) < 4:
            continue    # too short to identify a specific deposit
        if cand.lower() in _DESCRIPTIVE_TOKENS or not _looks_like_identifier(cand):
            continue    # a bare activity word names a class, not an enzyme:
                        # resolving it would attach a specific deposited
                        # sequence to what the paper left unidentified
        try:
            result = search_ncbi_protein(cand, organism=organism, max_results=5)
        except Exception as e:  # noqa: BLE001
            raise LookupUnavailable(f"NCBI protein search failed: {e}") from e
        if result.get("status") == "error":
            raise LookupUnavailable(result.get("summary") or "NCBI protein search unavailable")
        records = result.get("data") or []
        if records:
            break
    if not records:
        return None
    # A common symbol alone cannot establish which deposited sequence the
    # paper characterized. Keep it as a source-scoped lead for identity work.
    if not _known_organism(organism) and len(raw) <= 8 and _GENE_TOKEN_RE.match(raw):
        return None
    named_records = [r for r in records if r.get("title_names_query")]
    if named_records:
        records = named_records
    if len({r.get("sequence") for r in records if r.get("sequence")}) != 1:
        return None
    records.sort(key=lambda r: (not r.get("title_names_query"), -r.get("sequence_length", 0)))
    best = records[0]
    if not best.get("sequence"):
        return None
    return {
        "accession": best["accession"],
        "sequence": best["sequence"],
        "sequence_length": best.get("sequence_length"),
        "protein_name": best.get("title") or raw,
        "organism": best.get("organism") or organism,
        "identity_confirmed": bool(best.get("title_names_query")),
        "source": "ncbi_protein",
    }


def _register_named_enzymes_from_fulltext(
    run, query: str, dest: Path, manifest: list[dict], llm_client, register_fn,
    already: set, remaining: int, stats: dict | None = None,
) -> list[str]:
    """Literature-driven discovery channel: harvest enzymes NAMED in the fetched
    papers' body text and register each as a candidate.

    For each relevance-ranked paper, the LLM extracts the characterised enzymes
    and the cited/related enzymes (name + organism); each is resolved by
    name+organism (:func:`_resolve_named_enzyme`) and registered.  Literature
    builds on literature, so every fetched paper becomes a set of grounded leads
    — the route to an enzyme mentioned only by NAME (no accession in the text),
    which the deterministic accession miner cannot reach.  Needs an LLM; no-op
    without one.
    """
    if llm_client is None or remaining <= 0:
        return []
    if stats is None:
        stats = {}
    for counter in ("papers_processed", "chunks_processed", "extraction_failures", "named_leads", "unresolved_leads"):
        stats.setdefault(counter, 0)
    from enzyme_discovery_agent.tools.literature_extraction import extract_from_paper
    from enzyme_discovery_agent.models.candidate_registry import update_candidate_registry
    from enzyme_discovery_agent.models.literature_reading import reading_state, save_reading_state, TERMINAL_EXTRACTIONS
    from enzyme_discovery_agent.models.literature_leads import sequence_name_leads
    reading = reading_state(run)
    to_read = [meta for meta in manifest if meta.get("text_file")
               and reading["extractions"].get(meta.get("key"), {}).get("status") not in TERMINAL_EXTRACTIONS
               and reading["extractions"].get(meta.get("key"), {}).get("attempts", 0) < 2]
    to_read.sort(key=lambda meta: reading["extractions"].get(meta.get("key"), {}).get("chunks_read", 0))
    to_read = to_read[:config.LITERATURE_DISCOVERY_PAPERS_PER_STEP]

    # Target reaction direction disambiguates a named-enzyme resolution past a stale
    # DB label (see _resolve_named_enzyme's direction-gated fallback).  Best-effort.
    try:
        from enzyme_discovery_agent.tools.family_reactions import _target_profile_for_run
        _direction, _ = _target_profile_for_run(run)
    except Exception:  # noqa: BLE001 - resolution must not crash on target parsing
        _direction = None

    # Read each paper (one LLM extraction call) IN PARALLEL — the slow part —
    # then resolve + register SEQUENTIALLY so the remaining/dedup budget stays
    # correct.
    def _read_and_extract(meta):
        tf = meta.get("text_file")
        if not tf:
            return (meta, None)
        try:
            text = (dest / tf).read_text(errors="ignore")
        except OSError:
            return (meta, None)
        if not text.strip():
            return (meta, None)
        if getattr(llm_client, "budget_exhausted", False):
            return (meta, None)
        try:
            previous = reading["extractions"].get(meta.get("key"), {})
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            cursor = int(previous.get("cursor", 0)) if previous.get("text_sha256") == text_hash else 0
            end = min(len(text), cursor + 12000)
            kwargs = {'reading_objective': meta['reading_objective']} if meta.get('reading_objective', {}).get('question') else {}
            result = extract_from_paper(text[cursor:end], "", "", llm_client,
                                        query=query, discovery_only=True, **kwargs) or {}
            if getattr(llm_client, "budget_exhausted", False):
                return (meta, None)
            sequence_leads = sequence_name_leads(text) if cursor == 0 else []
            if not result and not sequence_leads:
                return (meta, None)
            result["sequence_identifier_leads"] = sequence_leads
            result["_chunk"] = {"start": cursor, "end": end, "total": len(text), "text_sha256": text_hash}
            return (meta, result)
        except Exception as e:  # noqa: BLE001 - never block mining
            logger.debug("named-enzyme extraction failed for %s: %s", tf, e)
            return (meta, {"sequence_identifier_leads": sequence_name_leads(text)})

    registered: list[str] = []
    try:
        paper_records = json.loads((dest / "papers_enzymes.json").read_text())
    except FileNotFoundError:
        paper_records = []
    # Extract independent papers in bounded parallel batches, then yield each
    # completed (meta, obj) in deterministic order so persistence, steering, and
    # quota stops stay safe and resumable without losing completed work.
    batch_workers = max(1, int(getattr(config, "LLM_FANOUT_WORKERS", 4)))

    def _iter_extracted(items: list[dict]):
        from enzyme_discovery_agent.steering import has_pending
        pos = 0
        while pos < len(items):
            if has_pending(run) or len(registered) >= remaining:
                break
            batch = items[pos:pos + batch_workers]
            pos += len(batch)
            if len(batch) > 1 and batch_workers > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(batch_workers, len(batch))) as pool:
                    results = list(pool.map(_read_and_extract, batch))
            else:
                results = [_read_and_extract(m) for m in batch]
            for pair in results:
                yield pair

    for meta, obj in _iter_extracted(to_read):
        stats["papers_processed"] += 1
        if len(registered) >= remaining:
            break
        if not obj:
            stats["extraction_failures"] += 1
            if not getattr(llm_client, "budget_exhausted", False):
                key = meta.get("key")
                old = reading["extractions"].get(key, {})
                reading["extractions"][key] = {**old, "status": "error", "attempts": old.get("attempts", 0) + 1}
            continue
        if obj.get("_chunk"):
            stats["chunks_processed"] += 1
        doi = meta.get("doi") or meta.get("key") or (meta.get("text_file") or "")
        enzymes = obj.get("enzymes") or []
        homologs = obj.get("homologs_or_related_enzymes") or []
        rec = next((row for row in paper_records if row.get("doi") == doi), None) or {
            "title": meta.get("title", ""), "doi": doi,
            "source": meta.get("source", ""), "format": meta.get("format", ""),
            "enzymes": [], "homologs": [],
        }
        if meta.get('reading_objective', {}).get('question'):
            answer = obj.get('reading_answer') or {}
            quote = answer.get('evidence_quote') if isinstance(answer, dict) else None
            chunk = obj.get('_chunk') or {}
            raw = (dest/meta['text_file']).read_text(errors='ignore')
            supplied = raw[chunk.get('start', 0):chunk.get('end', len(raw))]
            quote_verified = isinstance(quote, str) and bool(quote.strip()) and quote in supplied
            outcome = {'paper': doi, 'objective': meta['reading_objective'],
                'reported_answer': answer, 'quote_verified': quote_verified,
                'status': answer.get('status') if isinstance(answer, dict) and quote_verified and answer.get('status') in {'supported','contradicted','unresolved'} else 'unresolved',
                'source_path': str(dest/meta['text_file']), 'text_sha256': hashlib.sha256(raw.encode()).hexdigest(),
                'passage_scope': chunk,
                'scope': 'Passage-scoped model interpretation; quote presence does not establish entailment or activity.'}
            rec.setdefault('reading_outcomes', []).append(outcome)
            stats.setdefault('reading_outcomes', []).append(outcome)

        # (a) Enzymes whose sequence this paper DEPOSITED: attach the paper's
        #     name to the candidate the deposited-accession miner already
        #     registered (its UniProt annotation is often generic).  Enzymes
        # (b) named but not deposited here: resolve by name and register,
        #     carrying the paper's name as the candidate's label.
        # ``kind`` distinguishes an enzyme CHARACTERISED in this paper ("named":
        # the paper is directly relevant, a real evidence source) from one merely
        # CITED / named as a related analogue ("cited": a valid discovery LEAD,
        # but this paper does not characterise it — its evidence lives in its own
        # primary literature, reached later via its accession).
        def _handle(nm, org, gb, bucket, kind, functional_record=None):
            stats["named_leads"] += 1
            nm = (nm or "").strip()
            org = _known_organism(org)
            if not org:
                # Later text excerpts may omit an identity stated earlier in
                # this same paper. Carry only an unambiguous recorded organism.
                previous_organisms = {_known_organism(row.get("organism"))
                    for row in rec["enzymes"] + rec["homologs"]
                    if str(row.get("name") or "").casefold() == nm.casefold()}
                previous_organisms.discard("")
                if len(previous_organisms) == 1:
                    org = previous_organisms.pop()
            accs = []
            lookup_failed = False
            if gb:
                try:
                    accs = _resolve_embl_accession(gb)
                except LookupUnavailable:
                    accs, lookup_failed = [], True
                for acc in accs:
                    if acc not in already and len(registered) < remaining:
                        already.add(acc)
                        register_fn(acc, f"fulltext_genbank:{gb}", nm)
                        registered.append(acc)
                    if nm:
                        update_candidate_registry(run, acc, None, {"literature_name": nm})
            elif nm:
                try:
                    acc = _resolve_named_enzyme(nm, org, direction=_direction)
                except LookupUnavailable:
                    acc, lookup_failed = None, True
                if acc:
                    accs = [acc]
                    if acc not in already and len(registered) < remaining:
                        already.add(acc)
                        register_fn(acc, f"fulltext_{kind}:{nm}@{doi}", nm)
                        registered.append(acc)
                elif not lookup_failed and org:
                    # Absent from UniProt is not absent from the world: the
                    # sequence may be deposited in GenBank only.  Register it
                    # with the deposited sequence so it is evaluable without
                    # inventing UniProt annotation it does not have.
                    try:
                        dep = _resolve_named_enzyme_ncbi(nm, org)
                    except LookupUnavailable:
                        dep, lookup_failed = None, True
                    if dep and dep["accession"] not in already and len(registered) < remaining:
                        acc = dep["accession"]
                        accs = [acc]
                        already.add(acc)
                        register_fn(acc, f"fulltext_deposit:{nm}@{doi}", nm)
                        registered.append(acc)
                        update_candidate_registry(run, acc, None, {
                            "literature_name": nm,
                            "is_literature_deposit": True,
                            # Provenance, not the database label, establishes
                            # identity here.  A deposited sequence is routinely
                            # annotated with a generic activity (a characterised
                            # enzyme filed as a plain ligase, say), so the
                            # paper's naming must outrank the record's label
                            # rather than be demoted by it.
                            "identity_basis": ("paper_named_deposit"
                                               if dep["identity_confirmed"]
                                               else "database_index_match"),
                            "annotation_is_authoritative": False,
                            "identity_confirmed": dep["identity_confirmed"],
                            "sequence": dep["sequence"],
                            "sequence_length": dep["sequence_length"],
                            "protein_name": dep["protein_name"],
                            "organism": dep["organism"],
                            "deposit_source": dep["source"],
                        })
            bucket.append({"name": nm, "organism": org, "accessions": accs,
                           "genbank": gb,
                           "relationship": kind,
                           "lookup_failed": lookup_failed})
            for accession in accs:
                if nm:
                    update_candidate_registry(run, accession, None, {"literature_name": nm})
            if not accs:
                # A lead we could not look up is NOT evidence of absence; keep it
                # separate so a network blip is never read as "no such enzyme".
                stats["unresolved_leads"] += 1
                from enzyme_discovery_agent.models.literature_leads import register_literature_lead
                register_literature_lead(run, {**(functional_record or {}),"name": nm, "organism": org, "genbank": gb, "relationship": kind},
                                         meta, dest / meta["text_file"])
                if lookup_failed:
                    stats["lookup_failures"] = stats.get("lookup_failures", 0) + 1
                    with _RETRYABLE_LOCK:
                        _RETRYABLE_LEADS.append({"name": nm, "organism": org,
                                                 "genbank": gb, "kind": kind})

        for e in enzymes:
            _handle(e.get("name"), e.get("organism"), (e.get("genbank") or "").strip(),
                    rec["enzymes"], "named",e)
            # Only characterized records, never merely cited analogues, can
            # provide reaction evidence for a sparsely annotated accession.
            if obj.get("is_characterization_paper") and obj.get("paper_relevant") is not False:
                from enzyme_discovery_agent.models.literature_evidence import build_literature_evidence
                for acc in rec["enzymes"][-1]["accessions"]:
                    try:
                        evidence = build_literature_evidence(
                            acc, e, meta, dest / meta["text_file"],
                            identity_basis="deposited_accession" if e.get("genbank") else "resolved_name_and_organism")
                        update_candidate_registry(run, acc, None, {"literature_evidence": evidence})
                    except (OSError, KeyError, TypeError):
                        continue
        for h in homologs:
            _handle(h.get("name"), h.get("organism"), "", rec["homologs"], "cited",h)
        for lead in obj.get("sequence_identifier_leads") or []:
            _handle(lead["name"], "", lead["genbank"], rec["homologs"], "sequence_identifier_lead")
            for acc in rec["homologs"][-1]["accessions"]:
                update_candidate_registry(run, acc, None, {"literature_identifier_lead": {
                    "doi": doi, "genbank": lead["genbank"], "source_quote": lead["source_quote"],
                    "activity_validated": False,
                }})
        paper_records = [row for row in paper_records if row.get("doi") != doi]
        paper_records.append(rec)
        key = meta.get("key")
        old = reading["extractions"].get(key, {})
        # Empty model extractions remain retryable; explicit identifier leads
        # can advance discovery even when the weak model produces no names.
        chunk = obj.get("_chunk") or {}
        complete = not chunk or chunk["end"] >= chunk["total"]
        # A negative excerpt is not a negative whole paper. Continue through
        # unexamined text without requiring another identical model extraction.
        seen_relevant = old.get("seen_relevant", False) or obj.get("paper_relevant") is True or bool(enzymes or homologs)
        all_irrelevant = (old.get("all_irrelevant", True) and obj.get("paper_relevant") is False
                          and not seen_relevant)
        objective_answered = bool(meta.get('reading_objective', {}).get('question') and isinstance(obj.get('reading_answer'), dict))
        status = ("partial" if not complete else "done" if seen_relevant or obj.get("sequence_identifier_leads") or objective_answered
                  else "irrelevant" if all_irrelevant else "empty")
        reading["extractions"][key] = {"status": status, "attempts": 0 if status == "partial" else old.get("attempts", 0) + 1,
                                       "cursor": chunk.get("end", 0), "text_sha256": chunk.get("text_sha256"),
                                       "seen_relevant": seen_relevant, "all_irrelevant": all_irrelevant,
                                       "chunks_read": old.get("chunks_read", 0) + 1,
                                       "relevance_reason": obj.get("relevance_reason"),
                                       "extraction_mode": "discovery"}
        save_reading_state(run, reading)
        atomic_write_json(dest / "papers_enzymes.json", paper_records)

    save_reading_state(run, reading)

    # Second pass over leads whose lookup never COMPLETED.  A transient outage
    # or rate-limit during harvest would otherwise be recorded as "this enzyme
    # does not exist", which is the one error mode that silently loses a real
    # candidate with no trace in the candidate set.
    with _RETRYABLE_LOCK:
        pending, _RETRYABLE_LEADS[:] = list(_RETRYABLE_LEADS), []
    if pending:
        logger.info("Re-attempting %d lead(s) whose identity lookup failed", len(pending))
        recovered = 0
        for lead in pending:
            if len(registered) >= remaining:
                break
            try:
                if lead.get("genbank"):
                    accs = _resolve_embl_accession(lead["genbank"])
                else:
                    acc = _resolve_named_enzyme(lead["name"], lead.get("organism") or "",
                                                direction=_direction)
                    accs = [acc] if acc else []
            except LookupUnavailable:
                continue        # still unreachable; stays unresolved, not absent
            for acc in accs:
                if acc and acc not in already and len(registered) < remaining:
                    already.add(acc)
                    register_fn(acc, f"fulltext_retry:{lead['name']}", lead["name"])
                    registered.append(acc)
                    recovered += 1
        if stats is not None:
            stats["lookup_retry_recovered"] = recovered
            stats["unresolved_leads"] = max(0, stats.get("unresolved_leads", 0) - recovered)
        logger.info("Lookup retry recovered %d candidate(s)", recovered)

    try:
        (dest / "papers_enzymes.json").write_text(json.dumps(paper_records, indent=2) + "\n")
    except OSError:
        pass
    return registered


def seed_mechanism_literature(
    run_dir, query: str, substrate_smiles: str = "", llm_client=None,
    max_families: int | None = None, terms_per_family: int | None = None, per_source: int = 15,
    log_fn=None,
) -> int:
    """Run the derived mechanism families' literature search phrases as REAL
    searches and persist the hits into the run's literature pool.

    Why: discovery otherwise depends on the model choosing mechanism-oriented
    search terms.  When it anchors on the query's applied PRODUCT instead, the
    literature pool fills with materials / application papers and the
    characterised enzymes — named only in mechanism primary literature — are never
    read, so the full-text harvest has nothing to mine.  Executing the families'
    own search phrases guarantees the mechanism literature is present before the
    harvest runs.  The families and their phrases are LLM-PROPOSED strategy (the
    tools merely execute them); no answer is encoded here.  Returns the number of
    papers added.  Never raises — a seeding failure must not block the harvest.
    """
    run = Path(run_dir)
    try:
        from enzyme_discovery_agent.tools.mechanism_families import (
            derive_mechanism_families,
        )
        mf_path = run_file(run, 'mechanism_families.json')
        families: list[dict] = []
        if mf_path.exists():
            try:
                families = json.loads(mf_path.read_text())
            except (OSError, json.JSONDecodeError):
                families = []
        if not families and llm_client is not None:
            from enzyme_discovery_agent.models.target_reasoning import target_claims
            direction, _, topology = target_claims(run)
            families = derive_mechanism_families(
                query, substrate_smiles, llm_client,
                target_direction=direction, target_topology=topology)
            if families:
                try:
                    mf_path.write_text(json.dumps(families, indent=2) + "\n")
                except OSError:
                    pass
    except Exception as exc:  # noqa: BLE001 - never block the harvest
        logger.warning("Mechanism-seed derivation failed: %s", exc)
        return 0
    if not families:
        return 0

    terms: list[str] = []
    seen_terms: set[str] = set()
    selected_families = families if max_families is None else families[:max_families]
    for fam in selected_families:
        phrases = fam.get("literature_terms") or fam.get("descriptors") or []
        for t in phrases if terms_per_family is None else phrases[:terms_per_family]:
            t = (t or "").strip()
            if t and t.lower() not in seen_terms:
                seen_terms.add(t.lower())
                terms.append(t)
    if not terms:
        return 0

    from enzyme_discovery_agent.tools.literature import (
        search_europepmc,
        search_pubmed,
        search_semantic_scholar,
        search_openalex,
        search_crossref,
    )
    sources = (search_pubmed, search_europepmc, search_semantic_scholar, search_openalex, search_crossref)

    def _search_term(term: str) -> list[dict]:
        hits: list[dict] = []
        for fn in sources:
            try:
                r = fn(term, max_results=per_source, run_dir=str(run))
                if r.get("status") != "error":
                    hits.extend(r.get("data") or [])
            except Exception as exc:  # noqa: BLE001 - one source failing is fine
                logger.debug("mechanism-seed search failed (%s): %s", term[:50], exc)
        return hits

    lit_dir = run / "artifacts" / "literature"
    lit_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    with ThreadPoolExecutor(max_workers=config.FULLTEXT_HARVEST_WORKERS) as pool:
        results = list(pool.map(_search_term, terms))
    for term, hits in zip(terms, results):
        papers = [p for p in hits if isinstance(p, dict)]
        if not papers:
            continue
        try:
            import hashlib
            term_key = hashlib.sha256(term.encode()).hexdigest()[:16]
            (lit_dir / f"mechanism_seed_{term_key}.json").write_text(
                json.dumps({"tool": "mechanism_seed", "query": term,
                            "result": {"data": papers}}, indent=2) + "\n"
            )
            added += len(papers)
        except OSError:
            pass
    if log_fn and added:
        log_fn(f"  Mechanism-seed searches: added {added} paper(s) from "
               f"{len(terms)} mechanism search phrase(s) to the pool")
    return added


def mine_and_register_fulltext_accessions(
    run_dir, query: str, fetch_ceiling: int = 250, max_proteins: int = 400,
    log_fn=None, llm_client=None,
) -> list[str]:
    """Lean literature discovery: read a few open-access full texts and register the
    enzymes NAMED / CITED in them as discovered candidates.

    Two deliberate cost/quality choices (see the inline notes): (1) read only the
    top ``FULLTEXT_HARVEST_MAX_PAPERS`` DOWNLOADABLE papers in relevance order —
    paywalled papers fast-fail and are skipped — instead of LLM-relevance-gating and
    hammering the whole (mostly paywalled) pool; (2) do NOT regex-mine deposit-context
    accessions (that scooped wrong-direction / off-target enzymes for near-zero unique
    value).  Literature's grounded, irreplaceable channel is the LLM extraction of the
    enzymes a paper NAMES + CITES (``_register_named_enzymes_from_fulltext``), which
    reaches characterised enzymes invisible to database/family search.  No-op when
    ``llm_client`` is None (extraction needs it).
    """
    from enzyme_discovery_agent.models.candidate_registry import (
        load_candidate_registry,
        update_candidate_registry,
    )

    run = Path(run_dir)
    papers = _recover_literature_papers(run)
    if not papers:
        return []

    dest = run / "artifacts" / "fulltext"
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    manifest: list[dict] = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            manifest = []
    done = {m.get("key") for m in manifest}

    # On rolling harvests, select among unread papers. Selecting from the full
    # pool first lets the same already-read favorites consume every selection,
    # so a later search never contributes new characterization evidence.
    from enzyme_discovery_agent.models.literature_reading import reading_state, save_reading_state, deferred_papers, paper_signature
    reading = reading_state(run)
    model = str(getattr(llm_client, 'active_label', None) or getattr(llm_client, 'model_name', None) or type(llm_client).__name__)
    deferred = deferred_papers(run, model=model)
    papers = [p for p in papers if (key := _fulltext_key(p)) is not None and key not in done
              and paper_signature(p) not in deferred
              and reading["downloads"].get(key, {}).get("attempts", 0) < 2]

    # 1. Read the full text of a SMALL number of the most-relevant DOWNLOADABLE
    # papers — the lean "exploration" harvest.  We deliberately DO NOT LLM-relevance-
    # gate the pool or attempt the whole (~10^2, mostly paywalled) list: that spent
    # dozens of gate calls + paywall round-trips to read a handful of open-access
    # papers.  Instead we walk the pool in relevance order and DOWNLOAD until
    # FULLTEXT_HARVEST_MAX_PAPERS full texts are in hand (non-OA papers fast-fail and
    # are skipped).  Reading an off-topic paper is cheap here: only the per-paper
    # named/cited extraction (step 2) registers anything, and it judges relevance
    # itself.  A bare-title non-article filter drops posters/proceedings up front.
    from enzyme_discovery_agent.tools.literature_extraction import (
        _is_non_article,
        select_papers_to_read,
    )
    from enzyme_discovery_agent.tools.paper_relevance import (
        assess_primary_evidence,
        rank_papers_by_enzymology,
    )
    workers = config.FULLTEXT_HARVEST_WORKERS
    target_reads = min(fetch_ceiling, config.FULLTEXT_HARVEST_MAX_PAPERS,
                       config.LITERATURE_DISCOVERY_PAPERS_PER_STEP)
    from enzyme_discovery_agent.models.literature_reading import TERMINAL_EXTRACTIONS
    extraction_backlog = sum(m.get("text_file") is not None
        and reading["extractions"].get(m.get("key"), {}).get("status") not in TERMINAL_EXTRACTIONS
        and reading["extractions"].get(m.get("key"), {}).get("attempts", 0) < 2 for m in manifest)
    if extraction_backlog >= config.LITERATURE_DISCOVERY_PAPERS_PER_STEP:
        target_reads = 0
    # Let the AGENT REASON over titles+abstracts to pick which papers are most worth
    # reading IN FULL for the DERIVED target reaction: it recognises on-topic primary
    # biology and rejects chemical-synthesis / materials / review / off-topic papers
    # that merely share surface vocabulary — a judgement a keyword scorer cannot make.
    # Falls back to the cheap enzymology ranker (then the lexical+semantic consolidate
    # order) when no LLM is available or the call fails, so it never does worse.
    ranked = select_papers_to_read(
        run, papers, target_reads, llm_client, query,
        fallback=lambda: rank_papers_by_enzymology(
            run, papers,
            fallback=lambda: consolidate_pool(query, papers, max_results=len(papers))["ranked"],
        ),
    ) if target_reads else []
    if getattr(llm_client, "budget_exhausted", False):
        return []
    candidates = [p for p in _select_harvest_papers(ranked, done, len(ranked))
                  if not _is_non_article(p.get("title", ""))]
    # Only when NO LLM did the reasoned selection above do we fall back to a cheap
    # SOFT filter: drop reviews / inhibitor-only papers while enough primary studies
    # remain to fill the budget (never starving a metadata-sparse pool).  With LLM
    # selection this is skipped — the model already excluded those, and its reasoned
    # picks must not be overridden by a keyword heuristic.
    if llm_client is None:
        primary = []
        for _p in candidates:
            _ev = assess_primary_evidence(_p)
            if not _ev["review"] and not _ev["inhibitor_only"]:
                primary.append(_p)
        if len(primary) >= target_reads:
            candidates = primary

    # Download in relevance order until `target_reads` open-access full texts are in
    # hand, in parallel batches (downloads are I/O-bound).  Bound the attempts so a
    # fully-paywalled pool cannot spin (open-access yield is typically ~1 in 4-8).
    taken: set = set()
    fetched = 0
    attempted = 0
    attempt_ceiling = min(len(candidates), max(target_reads * 4, 8))
    i = 0
    while fetched < target_reads and i < attempt_ceiling:
        batch = candidates[i:i + min(workers, target_reads - fetched)]
        if not batch:
            break
        i += len(batch)
        plan = []
        for p in batch:
            key = _fulltext_key(p)
            attempts = reading["downloads"].get(key, {}).get("attempts", 0) + 1
            reading["downloads"][key] = {"attempts": attempts, "status": "started"}
            base = _paper_basename(p, _fulltext_key(p), dest, taken=taken)
            taken.add(base)
            plan.append((p, base))
        attempted += len(plan)
        save_reading_state(run, reading)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            recs = list(pool.map(lambda pb: fetch_one(pb[0], dest, basename=pb[1]), plan))
        for (paper, _), rec in zip(plan, recs):
            reading["downloads"][_fulltext_key(paper)]["status"] = "acquired" if rec else "unavailable"
            if rec and fetched < target_reads:
                reading_priority = {}
                try:
                    reading_priority = json.loads((run/'agent_state/literature_paper_priority.json').read_text())
                except (OSError, ValueError):
                    pass
                objective = reading_priority.get('objectives', {}).get(paper_signature(paper))
                if objective:
                    rec['reading_objective'] = objective
                manifest.append(rec)
                done.add(rec["key"])
                fetched += 1
        save_reading_state(run, reading)
    if log_fn:
        if target_reads == 0 and extraction_backlog:
            log_fn(f"  Full-text acquisition: deferred downloads; processing {extraction_backlog} cached paper(s) with unread text")
        else:
            log_fn(f"  Full-text acquisition: {fetched} new download(s), {attempted} attempted; "
                   f"{extraction_backlog} cached paper(s) pending extraction")
    if manifest:
        try:
            manifest_path.write_text(json.dumps(manifest, indent=2))
        except OSError:
            pass

    # 2. Literature-NAMED / CITED enzymes (below) are literature's grounded discovery
    #    channel.  Deposit-context regex accession-mining is intentionally REMOVED: it
    #    scooped wrong-direction / off-target accessions (e.g. an inhibitor paper's
    #    target enzyme) into the candidate set for near-zero unique value.
    registered: list[str] = []
    existing_before = set(load_candidate_registry(run).get("candidates", {}))
    step_stats = {"new_downloads": fetched, "download_attempts": attempted,
                  "cached_papers_pending_before": extraction_backlog}

    def _register(acc: str, source: str, lit_name: str = ""):
        meta = {"source_tool": source}
        if lit_name:
            meta["literature_name"] = lit_name
        existing = load_candidate_registry(run).get("candidates", {})
        update_candidate_registry(run, acc, None if acc in existing else "discovered", metadata=meta)
        registered.append(acc)

    # 3. Literature-NAMED / CITED enzymes: a paper names + characterises target-
    #    reaction enzymes (and cites related analogues) it may deposit no sequence
    #    for.  Resolve each by name+organism and register — the only route to an
    #    enzyme mentioned by NAME with no accession in the text, and the path that
    #    reaches the answer's own biosynthetic neighbourhood.  LLM-gated over the few
    #    downloaded papers' bodies; skipped when no llm_client.
    n_named = 0
    if llm_client is not None and len(registered) < max_proteins:
        try:
            named = _register_named_enzymes_from_fulltext(
                run, query, dest, manifest, llm_client, _register,
                already=set(registered), remaining=max_proteins - len(registered),
                stats=step_stats,
            )
            n_named = len(named)
        except Exception as exc:  # never let discovery block mining
            logger.warning("named-enzyme discovery failed: %s", exc)

    step_stats.update(new_candidates=len(set(registered) - existing_before),
                      existing_candidates_refreshed=len(set(registered) & existing_before))
    atomic_write_json(run / "agent_state" / "literature_harvest_step.json", step_stats)
    if log_fn:
        log_fn(
            f"  Full-text mining: {step_stats.get('chunks_processed', 0)} text chunk(s) processed "
            f"from {step_stats.get('papers_processed', 0)} paper(s); "
            f"{step_stats.get('extraction_failures', 0)} extraction failure(s); "
            f"{step_stats.get('unresolved_leads', 0)} unresolved name(s); "
            f"{step_stats['new_candidates']} new candidate(s), "
            f"{step_stats['existing_candidates_refreshed']} existing candidate(s) refreshed"
        )
    return registered


def write_fulltext_family_index(run_dir, log_fn=None) -> None:
    """Categorise the harvested full text BY ENZYME FAMILY.

    Joins the per-paper enzyme records (``papers_enzymes.json``, written during
    the harvest) to each resolved accession's family in the candidate registry,
    and writes two artifacts under ``artifacts/fulltext/``:
      * ``papers_enzymes.csv`` — one row per (paper, enzyme), sorted by family:
        family, enzyme, paper's name for it, organism, accession, role, title, doi;
      * ``families_index.json`` — family -> the papers/enzymes under it.
    Best run at finalization, when the registry carries each candidate's family.
    """
    import csv as _csv
    from enzyme_discovery_agent.models.candidate_registry import load_candidate_registry

    run = Path(run_dir)
    dest = run / "artifacts" / "fulltext"
    try:
        papers = json.loads((dest / "papers_enzymes.json").read_text())
    except (OSError, json.JSONDecodeError):
        return
    reg = load_candidate_registry(run).get("candidates", {})

    def _meta(acc):
        return (reg.get(acc) or {}).get("metadata", {})

    rows = []
    for p in papers:
        for role in ("enzymes", "homologs"):
            for ez in p.get(role, []):
                accs = ez.get("accessions") or [""]
                for acc in accs:
                    meta = _meta(acc)
                    rows.append({
                        "family": meta.get("interpro_family") or "(unresolved)",
                        "enzyme": (reg.get(acc) or {}).get("enzyme_name") or ez.get("name", ""),
                        "paper_name_for_enzyme": ez.get("name", ""),
                        "organism": ez.get("organism", ""),
                        "accession": acc,
                        "role": role[:-1],
                        "paper_title": p.get("title", ""),
                        "doi": p.get("doi", ""),
                    })
    rows.sort(key=lambda r: (r["family"], r["paper_title"]))

    try:
        with open(dest / "papers_enzymes.csv", "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=[
                "family", "enzyme", "paper_name_for_enzyme", "organism",
                "accession", "role", "paper_title", "doi",
            ])
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        logger.warning("could not write papers_enzymes.csv: %s", exc)

    families: dict[str, list] = {}
    for r in rows:
        families.setdefault(r["family"], []).append({
            "enzyme": r["enzyme"], "accession": r["accession"],
            "paper_title": r["paper_title"], "doi": r["doi"],
        })
    try:
        (dest / "families_index.json").write_text(json.dumps(families, indent=2) + "\n")
    except OSError:
        pass
    if log_fn:
        log_fn(f"  Full-text family index: {len(rows)} enzyme mentions across "
               f"{len(families)} families -> papers_enzymes.csv")
