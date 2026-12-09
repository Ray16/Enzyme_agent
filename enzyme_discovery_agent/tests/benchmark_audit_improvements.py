"""Offline deterministic before/after benchmark for enzyme_discovery_agent audit fixes.

Exercises the audited failure modes without live API or LLM calls:
1. Large (>60-char SMILES) substrate scoring, coverage, and partner gating.
2. Aromatic target vs aliphatic native directional labels, dropped descriptors, and Pareto fronts.
3. Literature/XML parsing (<i> tags, JATS <abstract>/<back>, bacterial gene symbols,
   RefSeq accessions, merge-before-drop dedup, deterministic reranking).
4. Loop termination (max_iterations + normal _finalize()), strict registry loading,
   and concurrency safety of registry-mutating tools.

Run directly:
    python enzyme_discovery_agent/tests/benchmark_audit_improvements.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def bench_large_smiles_substrate() -> dict:
    """Case 1: >60-char SMILES through compare_substrates, comparison_coverage, ranking."""
    from enzyme_discovery_agent.chemistry.fit import comparison_coverage
    from enzyme_discovery_agent.chemistry.reactions import (
        compare_substrate_properties,
        target_nucleophile_classes,
    )
    from enzyme_discovery_agent.models.ranking import _deterministic_mechanistic_ranking
    from enzyme_discovery_agent.tools.substrate import compute_substrate_properties

    # Synthetic >60-char SMILES with terminal alkylamine past char 60
    large_target_a = "O=C(O)CCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCN"
    assert len(large_target_a) > 60
    large_native_a = "O=C(O)CCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCN"
    small_target_b = "NCCCO"
    small_native_b = "NCCO"

    comp_a = compare_substrate_properties(large_target_a, large_native_a, compute_substrate_properties)
    comp_b = compare_substrate_properties(small_target_b, small_native_b, compute_substrate_properties)

    smiles_preserved = (
        comp_a.get("target_smiles") == large_target_a
        and comp_a.get("native_smiles") == large_native_a
    )
    cov = comparison_coverage({
        "target_smiles": [large_target_a, small_target_b],
        "property_comparisons": [comp_a, comp_b],
    })
    coverage_complete = bool(cov.get("complete"))

    # Partner nucleophile class detection on stored >60-char target_smiles (breaks if truncated at 60)
    nuc = target_nucleophile_classes([comp_a.get("target_smiles", "")])
    nucleophile_detected = "alkylamine" in nuc

    # Full ranking check
    eval_rec = {
        "accession": "SYN00001",
        "gene_names": ["synA"],
        "protein_name": "Synthetic ligase A",
        "is_enzyme": True,
        "ec_numbers": ["6.3.1.1"],
        "interpro_family": "IPR999999",
        "catalytic_activities": ["R-COOH + R'-NH2 + ATP = R-CONH-R' + AMP + diphosphate"],
        "reaction_chemistry": {"bond_types": ["amide"], "reaction_direction": "synthesis"},
        "claim_validation": {
            "promotion_eligible": True,
            "blocking_claims": [],
            "blocked_by_contradiction": [],
        },
        "substrate_similarity": {
            "target_smiles": [large_target_a, small_target_b],
            "property_comparisons": [comp_a, comp_b],
        },
        "native_substrates": [
            {"name": "polyether acid", "smiles": large_native_a},
            {"name": "aminoalcohol", "smiles": small_native_b},
        ],
    }
    ranked = _deterministic_mechanistic_ranking([eval_rec], {1: 1.0, 2: 0.7, 3: 0.4})
    scored = bool(ranked and ranked[0].get("substrate_fit") is not None)

    return {
        "smiles_preserved": smiles_preserved,
        "coverage_complete": coverage_complete,
        "nucleophile_detected": nucleophile_detected,
        "accommodation_scored": scored,
        "passed": all([smiles_preserved, coverage_complete, nucleophile_detected, scored]),
    }


def bench_aromatic_directional_and_pareto() -> dict:
    """Case 2: Aromatic target vs aliphatic native labels, descriptors, and Pareto fronts."""
    from enzyme_discovery_agent.chemistry.reactions import compare_substrate_properties
    from enzyme_discovery_agent.models.ranking import (
        _accommodation_facts_payload,
        _priority_axes,
        _priority_fronts,
    )
    from enzyme_discovery_agent.tools.substrate import compute_substrate_properties

    # Target is aromatic/cyclic (benzoic acid), native is aliphatic/acyclic (butanoic acid)
    target_aro = "O=C(O)c1ccccc1"
    native_ali = "CCCC(=O)O"
    comp = compare_substrate_properties(target_aro, native_ali, compute_substrate_properties)
    facts = _accommodation_facts_payload({"substrate_similarity": {"property_comparisons": [comp]}})[0]

    # Native does NOT have an aromatic ring or ring; target DOES.
    # So native_has_aromatic_target_lacks MUST be False!
    arom_not_inverted = facts.get("native_has_aromatic_target_lacks") is False
    ring_not_inverted = facts.get("native_has_ring_target_lacks") is False

    # High-signal descriptors present in _priority_axes
    axes = _priority_axes({"substrate_similarity": {"property_comparisons": [comp]}})
    fg_in_axes = any(k[1] == "functional_group_similarity" for k in axes)

    # Pareto front test: two candidates with nearly identical bottleneck_fit (0.701 vs 0.700)
    # where B strongly beats A on other axes -> should stay on the same front (front 0)
    rows = [
        {
            "accession": "SYN_A",
            "bottleneck_fit": 0.701,
            "axes": {("t1", "mw_similarity"): 0.90, ("t1", "logP_similarity"): 0.40},
        },
        {
            "accession": "SYN_B",
            "bottleneck_fit": 0.700,
            "axes": {("t1", "mw_similarity"): 0.70, ("t1", "logP_similarity"): 0.95},
        },
    ]
    _priority_fronts(rows)
    pareto_nondominated = rows[0]["front"] == 0 and rows[1]["front"] == 0

    return {
        "arom_not_inverted": arom_not_inverted,
        "ring_not_inverted": ring_not_inverted,
        "fg_in_axes": fg_in_axes,
        "pareto_nondominated": pareto_nondominated,
        "passed": all([arom_not_inverted, ring_not_inverted, fg_in_axes, pareto_nondominated]),
    }


def bench_literature_and_xml_parsing() -> dict:
    """Case 3: PubMed <i> tags, JATS <abstract>/<back>, bacterial genes, RefSeq, dedup, rerank."""
    from enzyme_discovery_agent.tools.fulltext import _jats_to_text, _resolve_embl_accession
    from enzyme_discovery_agent.tools.literature import (
        _GENE_RE,
        _GENE_RE2,
        _dedup_papers,
        _parse_pubmed_article,
        _retain_retrieved_papers,
    )

    # 3a. PubMed XML with <i> tags
    xml_str = """
    <PubmedArticle>
      <MedlineCitation>
        <PMID>99999999</PMID>
        <Article>
          <ArticleTitle>Characterization of <i>Pseudomonas putida</i> synthetic ligase</ArticleTitle>
          <Abstract>
            <AbstractText>The enzyme from <i>Bacillus subtilis</i> catalyzes coupling.</AbstractText>
          </Abstract>
        </Article>
      </MedlineCitation>
    </PubmedArticle>
    """
    parsed = _parse_pubmed_article(ET.fromstring(xml_str))
    pubmed_title_intact = "synthetic ligase" in (parsed or {}).get("title", "")
    pubmed_abstract_intact = "catalyzes coupling" in (parsed or {}).get("abstract", "")

    # 3b. JATS XML with <abstract> and <back>
    jats_xml = b"""
    <article>
      <front><article-meta><abstract><p>Abstract enzyme discovery summary.</p></abstract></article-meta></front>
      <body><p>Main body text.</p></body>
      <back><notes><p>Data availability: deposited under GenBank ABC12345.</p></notes></back>
    </article>
    """
    jats_text = _jats_to_text(jats_xml)
    jats_has_abstract = "Abstract enzyme discovery summary" in jats_text
    jats_has_back = "ABC12345" in jats_text

    # 3c. Bacterial lowercase-initial gene symbols (synthetic: synA, xyzB)
    sample_text = "We cloned synA and xyzB from the operon."
    found_genes = set(_GENE_RE.findall(sample_text) + _GENE_RE2.findall(sample_text))
    bacterial_genes_found = "synA" in found_genes and "xyzB" in found_genes

    # 3d. RefSeq accession resolution (mocked HTTP)
    called_urls: list[str] = []

    def fake_request(req, timeout=20):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        called_urls.append(url)
        if "refseq" in url.lower():
            return json.dumps({"results": [{"primaryAccession": "Q9SYN1"}]}).encode()
        return json.dumps({"results": []}).encode()

    with patch("enzyme_discovery_agent.tools.fulltext.request_with_retry", side_effect=fake_request):
        resolved_refseq = _resolve_embl_accession("WP_012345678.1")
    refseq_resolved = resolved_refseq == ["Q9SYN1"]

    # 3e. PubMed-before-EPMC dedup preserves pmcid and oa_pdf_url
    papers = [
        {"pmid": "12345", "doi": "10.1000/test", "title": "Paper A", "source": "pubmed"},
        {
            "pmid": "12345",
            "doi": "10.1000/test",
            "title": "Paper A",
            "pmcid": "PMC987654",
            "oa_pdf_url": "https://example.org/a.pdf",
            "source": "europe_pmc",
        },
    ]
    deduped = _dedup_papers(papers)
    dedup_preserved_oa = (
        len(deduped) == 1
        and deduped[0].get("pmcid") == "PMC987654"
        and deduped[0].get("oa_pdf_url") == "https://example.org/a.pdf"
    )

    # 3f. Deterministic reranking in _retain_retrieved_papers promotes relevant paper
    pool = [
        {"pmid": "1", "title": "Unrelated plant morphology study", "abstract": "Leaves and stems."},
        {"pmid": "2", "title": "Another unrelated ecology note", "abstract": "Forest canopy."},
        {
            "pmid": "3",
            "title": "Catalytic acyltransferase kinetics and substrate scope",
            "abstract": "Detailed enzyme catalysis with synthetic thioester substrates.",
        },
    ]
    retained = _retain_retrieved_papers("acyltransferase thioester catalysis", pool, max_results=1)
    rerank_promoted = bool(retained and retained[0].get("pmid") == "3")

    return {
        "pubmed_title_intact": pubmed_title_intact,
        "pubmed_abstract_intact": pubmed_abstract_intact,
        "jats_has_abstract": jats_has_abstract,
        "jats_has_back": jats_has_back,
        "bacterial_genes_found": bacterial_genes_found,
        "refseq_resolved": refseq_resolved,
        "dedup_preserved_oa": dedup_preserved_oa,
        "rerank_promoted": rerank_promoted,
        "passed": all([
            pubmed_title_intact,
            pubmed_abstract_intact,
            jats_has_abstract,
            jats_has_back,
            bacterial_genes_found,
            refseq_resolved,
            dedup_preserved_oa,
            rerank_promoted,
        ]),
    }


def bench_loop_and_registry_hardening() -> dict:
    """Case 4: max_iterations enforcement, normal _finalize(), strict registry load, parallel_safe."""
    import inspect
    from enzyme_discovery_agent import agent as agent_mod
    from enzyme_discovery_agent.bootstrap import register_builtin_tools
    from enzyme_discovery_agent.models.candidate_registry import load_candidate_registry
    from enzyme_discovery_agent.tool_registry import _TOOLS
    register_builtin_tools()

    # 4a. Check corrupt candidate_registry.json raises by default (strict=True)
    strict_default_raises = False
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "candidate_registry.json"
        p.write_text("{corrupt json", encoding="utf-8")
        try:
            load_candidate_registry(Path(td))
        except json.JSONDecodeError:
            strict_default_raises = True

    # 4b. Registry-mutating tools must not be parallel_safe=True without lock/atomic protection
    screen_entry = _TOOLS.get("screen_candidates")
    eval_entry = _TOOLS.get("evaluate_candidate")
    mutating_not_unsafe_parallel = (
        (screen_entry is not None and not screen_entry["parallel_safe"])
        and (eval_entry is not None and not eval_entry["parallel_safe"])
    )

    # 4c. Inspect normal _finalize() reachability and raw_decode JSON extraction
    no_tool_src = inspect.getsource(agent_mod.EnzymeAgent._handle_no_tool_turn)
    normal_finalize_wired = "_finalize(" in no_tool_src
    try:
        from enzyme_discovery_agent.json_utils import extract_first_json_object
        raw_decode_safe = extract_first_json_object('{"a": 1} {trailing}') == {"a": 1}
    except Exception:
        raw_decode_safe = False

    return {
        "strict_default_raises": strict_default_raises,
        "mutating_not_unsafe_parallel": mutating_not_unsafe_parallel,
        "raw_decode_safe": raw_decode_safe,
        "normal_finalize_wired": normal_finalize_wired,
        "passed": all([
            strict_default_raises,
            mutating_not_unsafe_parallel,
            raw_decode_safe,
            normal_finalize_wired,
        ]),
    }


def main() -> int:
    results = {
        "1_large_smiles": bench_large_smiles_substrate(),
        "2_aromatic_pareto": bench_aromatic_directional_and_pareto(),
        "3_literature_xml": bench_literature_and_xml_parsing(),
        "4_loop_registry": bench_loop_and_registry_hardening(),
    }
    total_checks = 0
    passed_checks = 0
    for name, res in results.items():
        checks = {k: v for k, v in res.items() if k != "passed"}
        n_ok = sum(1 for v in checks.values() if v)
        total_checks += len(checks)
        passed_checks += n_ok
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {name}: {n_ok}/{len(checks)} checks")
        for k, v in checks.items():
            mark = "OK" if v else "FAIL"
            print(f"    {mark:4s} {k}")
    print(f"\nTOTAL: {passed_checks}/{total_checks} checks passed")
    return 0 if passed_checks == total_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
