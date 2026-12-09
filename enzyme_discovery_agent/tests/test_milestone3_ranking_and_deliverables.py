"""TDD regression tests for Milestone 3: ranking, reranking, and deliverable consistency."""
from __future__ import annotations

import inspect
import unittest


class TestMilestone3RankingAndDeliverables(unittest.TestCase):
    def test_retain_retrieved_papers_bm25_reranking(self):
        from enzyme_discovery_agent.tools.literature import _retain_retrieved_papers

        papers = [
            {"pmid": "1", "title": "Plant leaf anatomy", "abstract": "Morphology of stems."},
            {"pmid": "2", "title": "Marine plankton survey", "abstract": "Oceanic sampling."},
            {
                "pmid": "3",
                "title": "Acyltransferase catalysis on thioester substrates",
                "abstract": "Kinetic characterization of thioester coupling enzyme.",
            },
        ]
        retained = _retain_retrieved_papers("acyltransferase thioester catalysis", papers, max_results=1)
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0]["pmid"], "3")

    def test_single_reviewed_member_family_allowed(self):
        from enzyme_discovery_agent.gates.family_relevance import _most_relevant_fold

        fold = _most_relevant_fold(["IPR900001"], count_cache={"IPR900001": 1})
        self.assertEqual(fold, "IPR900001")

    def test_asymmetric_steric_accommodation_and_descriptors(self):
        from enzyme_discovery_agent.chemistry.reactions import (
            compare_substrate_properties,
            whole_package_pair_fit,
        )
        from enzyme_discovery_agent.models.ranking import (
            _accommodation_facts_payload,
            _priority_axes,
        )
        from enzyme_discovery_agent.tools.substrate import compute_substrate_properties

        # Target ~88 Da (butanoic acid); larger native ~172 Da (decanoic acid) vs smaller native ~46 Da (formic acid)
        target = "CCCC(=O)O"
        larger_native = "CCCCCCCCCC(=O)O"
        smaller_native = "C(=O)O"

        comp_larger = compare_substrate_properties(target, larger_native, compute_substrate_properties)
        comp_smaller = compare_substrate_properties(target, smaller_native, compute_substrate_properties)

        self.assertIn("mw_accommodation", comp_larger)
        self.assertGreater(comp_larger["mw_accommodation"], comp_smaller["mw_accommodation"])
        self.assertGreater(whole_package_pair_fit(comp_larger), whole_package_pair_fit(comp_smaller))

        facts = _accommodation_facts_payload(
            {"substrate_similarity": {"property_comparisons": [comp_larger]}}
        )[0]
        for key in (
            "functional_group_similarity",
            "tpsa_similarity",
            "logP_similarity",
            "charge_ph8_target",
            "charge_ph8_native",
            "hbd_diff",
            "hba_diff",
            "rotatable_bonds_diff",
        ):
            self.assertIn(key, facts, f"Missing descriptor {key} in accommodation facts")

        axes = _priority_axes({"substrate_similarity": {"property_comparisons": [comp_larger]}})
        self.assertTrue(any(k[1] == "functional_group_similarity" for k in axes))

    def test_epsilon_tolerant_pareto_fronts(self):
        from enzyme_discovery_agent.models.ranking import _priority_fronts

        rows = [
            {
                "accession": "SYN_A",
                "bottleneck_fit": 0.701,
                "axes": {("t", "mw_similarity"): 0.90, ("t", "logP_similarity"): 0.40},
            },
            {
                "accession": "SYN_B",
                "bottleneck_fit": 0.700,
                "axes": {("t", "mw_similarity"): 0.70, ("t", "logP_similarity"): 0.95},
            },
            {
                "accession": "SYN_C",
                "bottleneck_fit": 0.400,
                "axes": {("t", "mw_similarity"): 0.95, ("t", "logP_similarity"): 0.95},
            },
        ]
        _priority_fronts(rows)
        self.assertEqual(rows[0]["front"], 0)
        self.assertEqual(rows[1]["front"], 0)
        self.assertGreater(rows[2]["front"], 0)

    def test_family_rank_map_preserves_stop_not_ranking_authority(self):
        from enzyme_discovery_agent.models.ranking import _family_rank_map

        fmap = _family_rank_map({"SYN_STOP"}, {"SYN_OK"})
        self.assertEqual(fmap.get("SYN_OK"), 0)
        self.assertNotIn("SYN_STOP", fmap)

    def test_deterministic_tail_table_rendered_past_rank_30(self):
        from enzyme_discovery_agent.output.report_generator import _render_overflow_ranking_table

        ranking = [
            {
                "rank": i,
                "accession": f"SYN{i:04d}",
                "gene": f"syn{i}",
                "tier": 2,
                "tier_label": "partial",
                "substrate_fit": 0.55,
                "evidence_level": "medium",
                "rationale": f"Synthetic rationale {i}",
            }
            for i in range(1, 34)
        ]
        acc_to_eval = {
            f"SYN{i:04d}": {
                "data": {
                    "accession": f"SYN{i:04d}",
                    "protein_name": f"Synthetic enzyme {i}",
                    "organism": "Synthetic sp.",
                    "ec_numbers": ["6.3.1.1"],
                }
            }
            for i in range(1, 34)
        }
        tail = _render_overflow_ranking_table(ranking, acc_to_eval, start_rank=31)
        self.assertIn("SYN0031", tail)
        self.assertIn("SYN0033", tail)
        self.assertNotIn("SYN0030", tail)

    def test_interpret_research_outcome_protected_in_has_focus_call(self):
        from enzyme_discovery_agent import agent as agent_mod

        src = inspect.getsource(agent_mod.EnzymeAgent._run)
        self.assertIn("interpret_research_outcome", src)


if __name__ == "__main__":
    unittest.main()
