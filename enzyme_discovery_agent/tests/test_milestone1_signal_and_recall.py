"""TDD regression tests for Milestone 1: signal-corruption and recall bug fixes."""
from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestMilestone1SignalAndRecall(unittest.TestCase):
    def test_large_smiles_not_truncated(self):
        from enzyme_discovery_agent.chemistry.fit import comparison_coverage
        from enzyme_discovery_agent.chemistry.reactions import (
            compare_substrate_properties,
            target_nucleophile_classes,
        )
        from enzyme_discovery_agent.tools.substrate import compute_substrate_properties

        large_t = "O=C(O)CCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCN"
        large_n = "O=C(O)CCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCOCCN"
        self.assertGreater(len(large_t), 60)

        comp = compare_substrate_properties(large_t, large_n, compute_substrate_properties)
        self.assertEqual(comp["target_smiles"], large_t)
        self.assertEqual(comp["native_smiles"], large_n)

        cov = comparison_coverage({
            "target_smiles": [large_t],
            "property_comparisons": [comp],
        })
        self.assertTrue(cov["complete"])
        self.assertIn("alkylamine", target_nucleophile_classes([comp["target_smiles"]]))

    def test_directional_aromaticity_and_cyclicity_labels(self):
        from enzyme_discovery_agent.chemistry.reactions import compare_substrate_properties
        from enzyme_discovery_agent.models.ranking import _accommodation_facts_payload
        from enzyme_discovery_agent.tools.substrate import compute_substrate_properties

        # Target is aromatic/cyclic, native is aliphatic/acyclic
        comp_t_aro = compare_substrate_properties(
            "O=C(O)c1ccccc1", "CCCC(=O)O", compute_substrate_properties
        )
        facts_t_aro = _accommodation_facts_payload(
            {"substrate_similarity": {"property_comparisons": [comp_t_aro]}}
        )[0]
        self.assertFalse(facts_t_aro["native_has_aromatic_target_lacks"])
        self.assertFalse(facts_t_aro["native_has_ring_target_lacks"])
        self.assertTrue(facts_t_aro["target_has_aromatic_native_lacks"])
        self.assertTrue(facts_t_aro["target_has_ring_native_lacks"])

        # Reverse: native is aromatic/cyclic, target is aliphatic/acyclic
        comp_n_aro = compare_substrate_properties(
            "CCCC(=O)O", "O=C(O)c1ccccc1", compute_substrate_properties
        )
        facts_n_aro = _accommodation_facts_payload(
            {"substrate_similarity": {"property_comparisons": [comp_n_aro]}}
        )[0]
        self.assertTrue(facts_n_aro["native_has_aromatic_target_lacks"])
        self.assertTrue(facts_n_aro["native_has_ring_target_lacks"])
        self.assertFalse(facts_n_aro["target_has_aromatic_native_lacks"])
        self.assertFalse(facts_n_aro["target_has_ring_native_lacks"])

    def test_blocked_by_contradiction_surfaced_in_decision_context(self):
        from enzyme_discovery_agent.models.candidate_registry import (
            update_candidate_registry,
        )
        from enzyme_discovery_agent.models.research_decisions import (
            decision_context,
            _root,
        )
        from enzyme_discovery_agent.state_store import atomic_write_json

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            update_candidate_registry(
                run_dir,
                "SYN0001",
                "rejected",
                metadata={
                    "protein_name": "Synthetic hydrolase",
                    "catalytic_activities": ["R-X + H2O = R-OH + HX"],
                    "claim_validation": {
                        "promotion_eligible": False,
                        "blocking_claims": ["reaction_direction"],
                        "blocked_by_contradiction": ["reaction_direction"],
                    },
                },
            )
            base = _root(run_dir)
            step_dir = base / "step_001"
            atomic_write_json(base / "state.json", {"last_decision": "step_001"})
            atomic_write_json(step_dir / "plan.json", {
                "hypothesis": "test",
                "tool_name": "evaluate_candidate",
            })
            atomic_write_json(step_dir / "result.json", {
                "status": "success",
                "summary": "evaluated",
                "data": {
                    "actual_sample": [{"accession": "SYN0001", "status": "rejected"}],
                    "attempted": 1,
                    "rejected": 1,
                },
            })
            ctx = decision_context(run_dir)
            records = ctx["previous_test"]["assessment"]["records"]
            self.assertEqual(records[0]["contradicted_claims"], ["reaction_direction"])

    def test_ec_6_5_phosphoester_and_isomerization(self):
        from enzyme_discovery_agent.chemistry.reactions import (
            check_bond_type_mismatch,
            classify_reaction_chemistry,
            extract_target_bond_type,
        )
        from enzyme_discovery_agent.models.target_reasoning import DIRECTIONS
        from enzyme_discovery_agent.static.ec_bond_map import EC_BOND_TYPE_MAP

        self.assertEqual(EC_BOND_TYPE_MAP[(6, 5)]["bond_type"], "phosphoester")
        target = extract_target_bond_type("phosphodiester hydrolysis")
        self.assertIn("phosphodiester", target["bond_types"])
        enzyme = classify_reaction_chemistry(["3.1.4.1"], [])
        warnings = check_bond_type_mismatch(enzyme, target)
        self.assertFalse(any("BOND TYPE MISMATCH" in w for w in warnings))
        self.assertIn("isomerization", DIRECTIONS)

    def test_redox_and_transamination_bond_canonicalization(self):
        from enzyme_discovery_agent.chemistry.reactions import (
            check_bond_type_mismatch,
            classify_reaction_chemistry,
        )

        # Aldehyde/alcohol redox target should match both EC 1.1 (C-OH) and EC 1.2 (C=O)
        target_redox = {
            "direction": "redox",
            "bond_types": ["C=O reduction (aldehyde to primary alcohol)"],
        }
        for ec in ("1.1.1.1", "1.1.1.2", "1.2.1.3"):
            enz = classify_reaction_chemistry([ec], [])
            w = check_bond_type_mismatch(enz, target_redox)
            self.assertFalse(any("BOND TYPE MISMATCH" in x for x in w), f"False mismatch for EC {ec}: {w}")

        # Amine oxidative deamination / transamination target should match EC 1.4 and EC 2.6
        target_amine = {
            "direction": "redox",
            "bond_types": ["C-N (primary aliphatic amine) cleavage", "C=O (aldehyde) formation"],
        }
        for ec in ("1.4.3.10", "1.4.3.21", "1.4.1.24", "2.6.1.18"):
            enz = classify_reaction_chemistry([ec], [])
            w = check_bond_type_mismatch(enz, target_amine)
            self.assertFalse(any("BOND TYPE MISMATCH" in x for x in w), f"False mismatch for EC {ec}: {w}")

        # Genuinely wrong bond type (glycosidic hydrolase) still flags mismatch
        enz_bad = classify_reaction_chemistry(["3.2.1.1"], [])
        w_bad = check_bond_type_mismatch(enz_bad, target_redox)
        self.assertTrue(any("BOND TYPE MISMATCH" in x for x in w_bad))

    def test_fetch_uniprot_light_includes_cc_function(self):
        from enzyme_discovery_agent.tools.reasoning import _fetch_uniprot_entry_light

        captured = []

        def fake_req(req, timeout=15):
            captured.append(req.full_url)
            return json.dumps({
                "primaryAccession": "SYN0002",
                "proteinDescription": {"recommendedName": {"fullName": {"value": "Synthase"}}},
                "comments": [{"commentType": "FUNCTION", "texts": [{"value": "Catalyzes X"}]}],
            }).encode()

        with patch("enzyme_discovery_agent.tools.reasoning.request_with_retry", side_effect=fake_req):
            _fetch_uniprot_entry_light("SYN0002")

        self.assertTrue(captured)
        self.assertIn("cc_function", captured[0])

    def test_pubmed_itertext_and_jats_abstract_back(self):
        from enzyme_discovery_agent.tools.fulltext import _jats_to_text
        from enzyme_discovery_agent.tools.literature import _parse_pubmed_article

        xml_str = """
        <PubmedArticle>
          <MedlineCitation>
            <PMID>12345678</PMID>
            <Article>
              <ArticleTitle>Enzyme from <i>Escherichia coli</i> K-12 catalyzes synthesis</ArticleTitle>
              <Abstract>
                <AbstractText Label="RESULTS">The <i>synA</i> gene product showed high activity.</AbstractText>
              </Abstract>
            </Article>
          </MedlineCitation>
        </PubmedArticle>
        """
        parsed = _parse_pubmed_article(ET.fromstring(xml_str))
        self.assertIn("Escherichia coli", parsed["title"])
        self.assertIn("catalyzes synthesis", parsed["title"])
        self.assertIn("synA", parsed["abstract"])
        self.assertIn("high activity", parsed["abstract"])

        jats = b"""
        <article>
          <front><article-meta><abstract><p>Summary of novel catalyst.</p></abstract></article-meta></front>
          <body><p>Body paragraph.</p></body>
          <back><sec><title>Data Availability</title><p>GenBank XYZ98765.</p></sec></back>
        </article>
        """
        text = _jats_to_text(jats)
        self.assertIn("Summary of novel catalyst", text)
        self.assertIn("Body paragraph", text)
        self.assertIn("XYZ98765", text)

    def test_trembl_ec_parsing_and_interpro_name(self):
        from enzyme_discovery_agent.tools import family_reactions as fr
        from enzyme_discovery_agent.tools.fulltext import _entry_ecs

        trembl_entry = {
            "proteinDescription": {
                "submissionNames": [
                    {"fullName": {"value": "Putative ligase"}, "ecNumbers": [{"value": "6.3.1.2"}]}
                ],
                "alternativeNames": [
                    {"ecNumbers": [{"value": "6.3.1.9"}]}
                ],
            }
        }
        self.assertIn("6.3.1.2", fr._member_ec(trembl_entry))
        self.assertIn("6.3.1.9", fr._member_ec(trembl_entry))
        self.assertIn("6.3.1.2", _entry_ecs(trembl_entry))
        self.assertIn("6.3.1.9", _entry_ecs(trembl_entry))

        fr._interpro_name_cache.pop("IPR999991", None)
        fake_payload = json.dumps({"metadata": {"name": {"name": "Synthetic fold domain"}}}).encode()
        with patch("enzyme_discovery_agent.tools.family_reactions.request_with_retry", return_value=fake_payload):
            resolved = fr.interpro_name("IPR999991")
        self.assertEqual(resolved, "Synthetic fold domain")

    def test_homolog_expansion_and_empty_entity_extraction_state_updates(self):
        from enzyme_discovery_agent.gates import AgentState
        from enzyme_discovery_agent.gates.entity_extraction import EntityExtractionGate
        from enzyme_discovery_agent.gates.homolog_expansion import HomologExpansionGate
        from enzyme_discovery_agent.models.candidate_registry import update_candidate_registry

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            update_candidate_registry(
                run_dir,
                "SYN0001",
                "evaluated",
                metadata={
                    "protein_name": "Synthetic enzyme",
                    "ec_numbers": ["6.3.1.1"],
                    "interpro_family": "IPR111111",
                    "claim_validation": {"promotion_eligible": True},
                },
            )
            state = AgentState(
                run_dir=run_dir,
                homolog_expansion_done=False,
                entity_extraction_done=False,
                accumulated_papers=[{"title": "Empty paper", "abstract": "Nothing here."}],
            )
            h_res = HomologExpansionGate().execute(state, [])
            self.assertTrue(h_res.intercept)
            self.assertTrue(h_res.state_updates.get("homolog_expansion_done"))

            e_res = EntityExtractionGate().execute(state, [])
            self.assertFalse(e_res.intercept)
            self.assertTrue(e_res.state_updates.get("entity_extraction_done"))

    def test_bacterial_gene_regex_refseq_and_version_strip(self):
        from enzyme_discovery_agent.tools.fulltext import _resolve_embl_accession
        from enzyme_discovery_agent.tools.literature import _GENE_RE, _GENE_RE2

        text = "Expression of synA, xyzB2, and fooC in host strain."
        genes = set(_GENE_RE.findall(text) + _GENE_RE2.findall(text))
        self.assertTrue({"synA", "xyzB2", "fooC"}.issubset(genes))

        def fake_req(req, timeout=20):
            if "refseq" in req.full_url.lower():
                return json.dumps({"results": [{"primaryAccession": "Q9SYN9"}]}).encode()
            return json.dumps({"results": []}).encode()

        with patch("enzyme_discovery_agent.tools.fulltext.request_with_retry", side_effect=fake_req):
            accs = _resolve_embl_accession("WP_012345678.1")
        self.assertEqual(accs, ["Q9SYN9"])

    def test_foldseek_pdb100_mapping(self):
        from enzyme_discovery_agent.tools.structural_homolog_search import _parse_foldseek_results

        payload = {
            "results": [
                {
                    "db": "pdb100",
                    "alignments": [
                        [
                            {
                                "target": "1abc-assembly1.cif.gz_A",
                                "theader": "1abc-assembly1.cif.gz_A Synthetic enzyme",
                                "alntmscore": 0.82,
                                "seqId": 31.5,
                            }
                        ]
                    ],
                }
            ]
        }
        unresolved = []
        with patch(
            "enzyme_discovery_agent.tools.structural_homolog_search._map_pdb_chain_to_uniprot",
            return_value="P99999",
        ):
            hits = _parse_foldseek_results(payload, "P00001", unresolved=unresolved)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["accession"], "P99999")
        self.assertEqual(unresolved, [])

    def test_literature_dedup_merges_fields_before_dropping(self):
        from enzyme_discovery_agent.tools.literature import _dedup_papers

        papers = [
            {"pmid": "55555", "doi": "10.1000/xyz", "title": "Enzyme Study", "source": "pubmed"},
            {
                "pmid": "55555",
                "doi": "10.1000/xyz",
                "title": "Enzyme Study",
                "pmcid": "PMC123456",
                "oa_pdf_url": "https://example.org/paper.pdf",
                "source": "europe_pmc",
            },
        ]
        deduped = _dedup_papers(papers)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].get("pmcid"), "PMC123456")
        self.assertEqual(deduped[0].get("oa_pdf_url"), "https://example.org/paper.pdf")


if __name__ == "__main__":
    unittest.main()
