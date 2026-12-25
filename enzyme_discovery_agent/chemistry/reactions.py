"""Reaction chemistry utilities: classification, bond-type matching, substrate comparison.

Pure functions with no imports from models/ to avoid circular dependencies.
Extracted from the original tools/reasoning.py.
"""

from __future__ import annotations

import json
import logging
import math
import re
import urllib.parse
import urllib.request

from enzyme_discovery_agent import config
from enzyme_discovery_agent.models.target_profile import OPPOSITE_DIRECTIONS
from enzyme_discovery_agent.static.ec_bond_map import EC_BOND_TYPE_MAP
from enzyme_discovery_agent.tools._http import request_with_retry

logger = logging.getLogger("enzyme_agent")

# --------------------------------------------------------------------------
# ChEBI SMILES resolution (module-level cache)
# --------------------------------------------------------------------------
_chebi_smiles_cache: dict[str, str | None] = {}
_chebi_name_cache: dict[str, str | None] = {}
_chebi_alias_cache: dict[str, list[str]] = {}


def resolve_chebi_smiles(chebi_id: str) -> str | None:
    """Resolve a ChEBI ID to a SMILES string via the EBI OLS4 API."""
    if not chebi_id.startswith("CHEBI:"):
        chebi_id = f"CHEBI:{chebi_id}"

    if chebi_id in _chebi_smiles_cache:
        return _chebi_smiles_cache[chebi_id]

    numeric_id = chebi_id.replace("CHEBI:", "")
    iri = urllib.parse.quote_plus(f"http://purl.obolibrary.org/obo/CHEBI_{numeric_id}")
    url = f"https://www.ebi.ac.uk/ols4/api/ontologies/chebi/terms?iri={iri}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        data = json.loads(request_with_retry(req, timeout=15).decode())
        terms = data.get("_embedded", {}).get("terms", [])
        for term in terms:
            names=[term.get('label'),*(term.get('synonyms') or [])]
            _chebi_alias_cache[chebi_id]=list(dict.fromkeys(n for n in names if isinstance(n,str) and n))
            annotation = term.get("annotation", {})
            smiles_list = annotation.get("smiles_string", [])
            if smiles_list:
                smiles = smiles_list[0].strip()
                _chebi_smiles_cache[chebi_id] = smiles
                name = term.get("label")
                if name:
                    _chebi_name_cache[chebi_id] = name
                return smiles
            name = term.get("label")
            if name:
                _chebi_name_cache[chebi_id] = name
    except Exception as e:
        logger.debug("ChEBI SMILES lookup failed for %s: %s", chebi_id, e)
        return None  # Transport failure is retryable, never a cached negative.

    logger.info("ChEBI response contains no SMILES for %s", chebi_id)
    _chebi_smiles_cache[chebi_id] = None
    return None


def get_chebi_names(chebi_id: str) -> list[str]:
    """Return cached authoritative labels and aliases without another lookup."""
    key=chebi_id if chebi_id.startswith('CHEBI:') else 'CHEBI:'+chebi_id
    names=[get_chebi_name(key),*_chebi_alias_cache.get(key,[])]
    return list(dict.fromkeys(n for n in names if n))


def get_chebi_name(chebi_id: str) -> str | None:
    """Return cached ChEBI compound name, or None if not yet resolved."""
    if not chebi_id.startswith("CHEBI:"):
        chebi_id = f"CHEBI:{chebi_id}"
    return _chebi_name_cache.get(chebi_id)


_name_smiles_cache: dict[str, str | None] = {}
_name_identity_cache: dict[str, dict] = {}


def resolve_named_substrate_identity(name: str) -> dict | None:
    """Resolve a named input to a unique, database-backed chemical identity.

    Parsing a SMILES checks validity, not agreement with a compound name.
    Ambiguous or unavailable identities remain unresolved. Transient lookup
    failures are not permanently cached as negative chemical evidence.
    """
    key = name.strip().lower()
    if not key:
        return None
    if key in _name_identity_cache:
        return dict(_name_identity_cache[key])
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
           f"{urllib.parse.quote(name.strip(), safe='')}/property/IsomericSMILES,MolecularFormula/JSON")
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        raw = request_with_retry(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=20)
        entries = json.loads(raw.decode()).get("PropertyTable", {}).get("Properties", [])
        identities = {}
        for entry in entries:
            smiles = entry.get("SMILES") or entry.get("IsomericSMILES")
            mol = Chem.MolFromSmiles(smiles or "")
            if mol is None or not smiles:
                continue
            formula = rdMolDescriptors.CalcMolFormula(mol)
            if formula != entry.get("MolecularFormula") or not entry.get("CID"):
                continue
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
            identities[canonical] = {"name": name, "smiles": canonical,
                "molecular_formula": formula, "pubchem_cid": entry["CID"],
                "source_url": url, "verification": "database_identity_and_formula"}
        if len(identities) != 1:
            logger.warning("Named substrate identity unresolved or ambiguous: %s", name)
            return None
        identity = next(iter(identities.values()))
        _name_identity_cache[key] = identity
        return dict(identity)
    except Exception as exc:
        logger.warning("Named substrate identity lookup failed for %s: %s", name, type(exc).__name__)
        return None


def _pubchem_name_to_smiles(name: str) -> str | None:
    """Resolve one chemical name to a canonical SMILES via PubChem PUG REST."""
    key = name.strip().lower()
    if not key:
        return None
    if key in _name_smiles_cache:
        return _name_smiles_cache[key]
    smiles = None
    # Try the modern property token first, then the legacy one: PubChem renamed
    # CanonicalSMILES -> SMILES/ConnectivitySMILES across API versions, and which
    # one a deployment serves is not stable.
    for prop in ("SMILES", "CanonicalSMILES", "IsomericSMILES"):
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               f"{urllib.parse.quote(name.strip())}/property/{prop}/JSON")
        try:
            raw = request_with_retry(
                urllib.request.Request(url, headers={"Accept": "application/json"}),
                timeout=20,
            )
            props = json.loads(raw.decode()).get("PropertyTable", {}).get("Properties", [])
            for entry in props:
                val = entry.get(prop) or entry.get("SMILES") or entry.get("CanonicalSMILES")
                if val:
                    smiles = val.strip()
                    break
        except Exception as e:  # noqa: BLE001 - try the next property token
            logger.debug("PubChem name->SMILES failed for %s (%s): %s", name, prop, e)
        if smiles:
            break
    _name_smiles_cache[key] = smiles
    return smiles


_SUBSTRATE_REASON_SYSTEM = (
    "At the start of an enzyme-discovery task you reason about the target reaction "
    "and its substrates. From the query, identify the CHEMICAL SUBSTRATES (the "
    "reaction inputs / reactants the enzyme must act on). Extract compound names; "
    "do not invent SMILES or atom connectivity. Chemical identity will be checked "
    "against a database. Return ONLY JSON: {\"substrates\":[{\"name\":\"..\","
    "\"source_quote\":\"exact substrate-name phrase copied from the query\"}]}. "
    "Substrates only — not enzymes, not products, not solvents or cofactors. "
    "Before responding, check that every listed entity is a user-mentioned reactant. "
    "If the query names no specific substrate, "
    'return {"substrates":[]}.'
)


def reason_target_substrate_smiles(query: str, llm_client, on_validation=None) -> str | None:
    """Extract input names, then verify their database identities before scoring.

    Optional legacy model-proposed SMILES are compared to the reference and
    corrected, never trusted just because they parse. Every named input must
    resolve; a partially resolved mixture is not treated as the complete target.
    """
    if not query or llm_client is None:
        return None
    try:
        response = llm_client.call(
            messages=[{"role": "system", "content": _SUBSTRATE_REASON_SYSTEM},
                      {"role": "user", "content": query}],
            temperature=config.LLM_TEMPERATURE,
            timeout=max(config.LLM_TIMEOUT, 60),
            max_tokens=2048,
        )
        from enzyme_discovery_agent.json_utils import extract_first_json_object
        content = response.choices[0].message.content or ""
        obj = extract_first_json_object(content)
        if obj is None:
            raise ValueError("No JSON object in substrate reasoning response")
    except Exception as exc:  # noqa: BLE001 - degrade to the raw-text path
        logger.debug("substrate reasoning failed: %s", exc)
        return None

    try:
        from rdkit import Chem
    except Exception:  # noqa: BLE001
        Chem = None
    out = []
    unresolved = False
    for s in obj.get("substrates") or []:
        if not isinstance(s, dict):
            continue
        name = str(s.get("name", "")).strip()
        smi = str(s.get("smiles", "")).strip()
        quote = str(s.get("source_quote", "")).strip()
        grounded = bool(quote and quote.casefold() in query.casefold()) or bool(
            name and name.casefold() in query.casefold())
        identity = resolve_named_substrate_identity(name) if grounded else None
        audit = {"name": name, "source_quote": quote, "grounded_in_query": grounded,
                 "model_proposed_smiles": smi or None, "identity": identity,
                 "status": "verified" if identity else "unresolved_identity"}
        if identity:
            if smi:
                proposal = Chem.MolFromSmiles(smi) if Chem is not None else None
                matches = proposal is not None and Chem.MolToSmiles(proposal, isomericSmiles=True) == identity["smiles"]
                audit["proposal_matches_reference"] = bool(matches)
                if not matches:
                    audit["status"] = "model_proposal_corrected"
                    logger.warning("Corrected model-proposed substrate structure using the named database identity: %s", name)
            out.append(identity["smiles"])
        else:
            unresolved = True
        if on_validation is not None:
            on_validation(audit)
    return ".".join(out) if out and not unresolved else None


def resolve_substrate_names_to_smiles(text: str | None) -> str | None:
    """Resolve a free-text substrate description to a dot-joined SMILES string.

    The target substrates come straight from the user's query (they are the
    reaction inputs, not any answer enzyme), so resolving them to structure is
    task setup, not leakage.  Splits a phrase like "A and B (context note)" into
    individual reagent names, drops parenthetical qualifiers, and resolves each
    via PubChem; returns the components joined by '.' (RDKit's mixture form) so
    substrate-accommodation comparison has real structures to score against.
    Returns None if nothing resolves, leaving the axis inactive rather than
    guessing.
    """
    if not text:
        return None
    core = re.sub(r"\(.*?\)", " ", text)          # drop parenthetical context notes
    parts = re.split(r"\band\b|[,;+/]", core, flags=re.IGNORECASE)
    names = [p.strip(" .") for p in parts if p.strip(" .")]
    resolved: list[str] = []
    for name in names:
        # Skip obvious non-reagent words that survive splitting.
        if len(name) < 3 or name.lower() in {"monomer", "monomers", "substrate", "substrates"}:
            continue
        identity = resolve_named_substrate_identity(name)
        if identity:
            resolved.append(identity["smiles"])
        else:
            return None
    return ".".join(resolved) if resolved else None


# --------------------------------------------------------------------------
# Reaction chemistry classification
# --------------------------------------------------------------------------

def classify_reaction_chemistry(
    ec_numbers: list[str],
    catalytic_activities: list[str],
) -> dict:
    """Classify the bond type formed/broken by an enzyme using IUBMB EC rules.

    Uses the comprehensive EC mapping table plus reaction-text heuristics.
    Returns a dict with bond_types, reaction_direction, bond_context, and indicators.
    """
    bond_types: set[str] = set()
    directions: set[str] = set()
    contexts: list[str] = []
    indicators: list[str] = []

    for ec in ec_numbers:
        parts = ec.replace("-", "").split(".")
        if len(parts) < 2:
            continue
        try:
            ec_class = int(parts[0])
            ec_subclass = int(parts[1]) if parts[1] else None
        except (ValueError, IndexError):
            continue

        if ec_subclass is None:
            continue
        try:
            ec_subsub = int(parts[2]) if len(parts) > 2 and parts[2] else None
        except ValueError:
            ec_subsub = None

        # Prefer a sub-subclass entry when one exists. The two-level map is too
        # coarse where one subclass spans different electrophiles: EC 3.1 is
        # "ester hydrolase", but 3.1.4/3.1.8 attack a PHOSPHORUS centre while
        # 3.1.1 attacks a carbonyl carbon. Collapsing them lets a
        # phosphoesterase match a carbonyl target.
        key = (ec_class, ec_subclass, ec_subsub) if ec_subsub is not None else None
        if key not in EC_BOND_TYPE_MAP:
            key = (ec_class, ec_subclass)
        if key in EC_BOND_TYPE_MAP:
            entry = EC_BOND_TYPE_MAP[key]
            bond_types.add(entry["bond_type"])
            directions.add(entry["direction"])
            contexts.append(entry["context"])

    for cat in catalytic_activities:
        cat_lower = cat.lower()

        if re.search(r"\bcoa\b", cat_lower):
            if "thioester" not in bond_types:
                bond_types.add("thioester")
            indicators.append("CoA in reaction")

        if re.search(
            r"\[acp\]|\[arcp\]|holo-\[|carrier\s+protein|pantetheine|\bACP\b",
            cat, re.IGNORECASE,
        ):
            if "thioester" not in bond_types:
                bond_types.add("thioester")
            indicators.append("carrier protein in reaction")

        if re.search(r"\bNH[34]\+?\b|\bammonia\b|\bammonium\b", cat, re.IGNORECASE):
            indicators.append("releases ammonia (primary amide substrate)")

    direction = None
    if len(directions) == 1:
        direction = directions.pop()
    elif directions:
        direction = sorted(directions)[0]

    return {
        "bond_types": sorted(bond_types),
        "reaction_direction": direction,
        "bond_context": contexts,
        "indicators": indicators,
    }


# --------------------------------------------------------------------------
# NTP-dependent activation chemistry
# --------------------------------------------------------------------------

_NTP_RE = re.compile(r"\b([AGCUI])TP\b", re.IGNORECASE)
_NMP_RE = re.compile(r"\b([AGCUI])MP\b", re.IGNORECASE)
_NDP_RE = re.compile(r"\b([AGCUI])DP\b", re.IGNORECASE)
_PPI_RE = re.compile(r"\b(?:diphosphate|pyrophosphate|PPi)\b", re.IGNORECASE)
_PI_RE = re.compile(r"(?<!di)(?<!pyro)\b(?:orthophosphate|phosphate|Pi)\b", re.IGNORECASE)


def _reaction_sides(equation: str) -> tuple[str, str] | None:
    """Split an explicit reaction equation without guessing its direction."""
    parts = re.split(r"\s+(?:=|->|=>|→)\s+", str(equation), maxsplit=1)
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def derive_activation_mechanism(catalytic_activities: list[str] | None) -> dict | None:
    """Derive the attacked NTP phosphorus from explicit native reaction sides.

    NTP -> NMP + PPi identifies nucleotidyl transfer at P-alpha; NTP -> NDP + Pi
    identifies phosphoryl transfer at P-gamma. Conflicting equations are retained
    as a conflict and never resolved by voting.
    """
    observations = []
    for equation in catalytic_activities or []:
        sides = _reaction_sides(str(equation))
        if not sides:
            continue
        reactants, products = sides
        ntps = {m.group(1).upper() for m in _NTP_RE.finditer(reactants)}
        if not ntps:
            continue
        product_nmps = {m.group(1).upper() for m in _NMP_RE.finditer(products)}
        product_ndps = {m.group(1).upper() for m in _NDP_RE.finditer(products)}
        for base in sorted(ntps):
            if base in product_nmps and base not in product_ndps:
                observations.append({
                    "activation_mode": "acyl_adenylate",
                    "reactive_phosphate": "Palpha",
                    "reactive_atom": "PA",
                    "leaving_group_atom": "O3A",
                    "nucleotide": f"{base}TP",
                    "corroborated": bool(_PPI_RE.search(products)),
                    "equation": str(equation),
                })
            elif base in product_ndps and base not in product_nmps:
                observations.append({
                    "activation_mode": "acyl_phosphate",
                    "reactive_phosphate": "Pgamma",
                    "reactive_atom": "PG",
                    "leaving_group_atom": "O3B",
                    "nucleotide": f"{base}TP",
                    "corroborated": bool(_PI_RE.search(products)),
                    "equation": str(equation),
                })

    if not observations:
        return None
    signatures = {
        (item["activation_mode"], item["nucleotide"]) for item in observations
    }
    if len(signatures) != 1:
        return {
            "status": "conflicting",
            "confidence": "low",
            "observations": observations,
            "basis": {
                "source_type": "uniprot_catalytic_activity",
                "derivation_rule": "NTP_product_signature",
            },
        }

    result = dict(observations[0])
    result["status"] = "assigned"
    result["confidence"] = (
        "high" if all(item["corroborated"] for item in observations) else "medium"
    )
    result["basis"] = {
        "source_type": "uniprot_catalytic_activity",
        "source_value": result.pop("equation"),
        "derivation_rule": (
            "NTP_to_NMP_plus_PPi"
            if result["activation_mode"] == "acyl_adenylate"
            else "NTP_to_NDP_plus_Pi"
        ),
        "confidence": result["confidence"],
    }
    result.pop("corroborated", None)
    return result


_METAL_CCD = {
    "mg": "MG", "magnesium": "MG", "mn": "MN", "manganese": "MN",
    "zn": "ZN", "zinc": "ZN", "co": "CO", "cobalt": "CO",
    "ca": "CA", "calcium": "CA", "fe": "FE", "iron": "FE",
}
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}
_METAL_COUNT_RE = re.compile(
    r"\b(\d+|one|two|three|four)\s+"
    r"(mg|mn|zn|co|ca|fe|magnesium|manganese|zinc|cobalt|calcium|iron)"
    r"(?:\(\d\+\))?\s+(?:ion|ions)\b",
    re.IGNORECASE,
)


def _metal_ccd(name: str) -> str | None:
    for token, ccd in _METAL_CCD.items():
        if re.search(rf"\b{re.escape(token)}\b", str(name), re.IGNORECASE):
            return ccd
    return None


def derive_modeling_cofactors(
    catalytic_activities: list[str] | None,
    cofactor_names: list[str] | None = None,
    cofactor_notes: list[str] | None = None,
) -> dict:
    """Project source-supported NTP cofactors when an NTP signature is present.

    This is an optional chemistry adapter, not a universal cofactor requirement.
    A reaction with no NTP returns an empty, non-error projection so other
    mechanism classes can be handled by their own grounded mechanism evidence.
    """
    activation = derive_activation_mechanism(catalytic_activities)
    cofactors = []
    unresolved = []
    if activation is None:
        return {"cofactors": [], "unresolved": [], "applicable": False}
    if activation and activation.get("status") == "assigned":
        ntp = activation["nucleotide"]
        cofactors.append({
            "name": ntp,
            "ccd": ntp,
            "count": 1,
            "role": "nucleotide_substrate",
            "basis": activation["basis"],
            "confidence": activation["confidence"],
        })
    elif activation and activation.get("status") == "conflicting":
        unresolved.append("conflicting nucleotide activation signatures")

    metal_ccds = []
    for name in cofactor_names or []:
        ccd = _metal_ccd(name)
        if ccd and ccd not in metal_ccds:
            metal_ccds.append(ccd)
    count_by_metal = {}
    count_note_by_metal = {}
    for note in cofactor_notes or []:
        match = _METAL_COUNT_RE.search(note)
        if match:
            token = match.group(1).lower()
            count = _NUMBER_WORDS.get(token) or int(token)
            ccd = _metal_ccd(match.group(2))
            if ccd:
                count_by_metal.setdefault(ccd, count)
                count_note_by_metal.setdefault(ccd, note)

    if len(metal_ccds) == 1 and metal_ccds[0] in count_by_metal:
        metal_ccd = metal_ccds[0]
        cofactors.append({
            "name": metal_ccd,
            "ccd": metal_ccd,
            "count": count_by_metal[metal_ccd],
            "role": "catalytic_metal",
            "basis": {
                "source_type": "uniprot_cofactor_annotation",
                "source_value": count_note_by_metal[metal_ccd],
                "derivation_rule": "explicit_metal_identity_and_count",
                "confidence": "high",
            },
            "confidence": "high",
        })
    elif metal_ccds:
        unresolved.append("catalytic metal identity or stoichiometry is not uniquely annotated")
    elif activation:
        unresolved.append("required catalytic metal identity and stoichiometry are unverified")

    return {"cofactors": cofactors, "unresolved": unresolved, "applicable": True}


def extract_target_bond_type(target_reaction_type: str) -> dict:
    """Parse the target_reaction_type string for bond type and direction keywords."""
    target_lower = target_reaction_type.lower()
    target_bonds: set[str] = set()
    target_direction = None

    # A keyword may map to SEVERAL bond types when the linkage genuinely has
    # mixed character.  A carbamate (R-NH-CO-O-R') is simultaneously ester-like
    # and amide-like: the acyl carbon bears both an O and an N substituent, and
    # which bond breaks depends on the mechanism.  Emitting only a standalone
    # "carbamate" token would be worse than emitting nothing, because the EC
    # bond map never classifies an enzyme as "carbamate", so the downstream
    # comparison would report a mismatch against every candidate.
    bond_keywords = [
        ("thioester", ("thioester",)),
        ("phosphoester", ("phosphoester",)),
        ("phosphodiester", ("phosphodiester",)),
        ("glycosidic", ("glycosidic",)),
        ("disulfide", ("S-S",)),
        ("peptide", ("peptide",)),
        ("carbamate", ("ester", "amide", "C-N")),
        ("urethane", ("ester", "amide", "C-N")),
        ("amide", ("amide",)),
        ("amidation", ("amide",)),
        ("ester", ("ester",)),
        ("ether", ("ether",)),
        ("c-c bond", ("C-C",)),
        ("c-n bond", ("C-N",)),
        ("c-o bond", ("C-O",)),
        ("c-s bond", ("C-S",)),
        ("c-oh", ("C-OH",)),
        ("c=o", ("C=O",)),
        ("c-h", ("C-H",)),
        ("c-n", ("C-N",)),
        ("c-c", ("C-C",)),
        ("c-o", ("C-O",)),
        ("c-s", ("C-S",)),
        ("alcohol", ("C-OH",)),
        ("aldehyde", ("C=O",)),
        ("ketone", ("C=O",)),
        ("carbonyl", ("C=O",)),
        ("deamination", ("C-N",)),
        ("transamination", ("C-N",)),
        ("aminotransferase", ("C-N",)),
        ("transaminase", ("C-N",)),
        ("amine oxidase", ("C-N",)),
        ("amine dehydrogenase", ("C-N",)),
    ]
    for keyword, bond_types in bond_keywords:
        if re.search(r"(?<![a-z0-9])(?:poly)?" + re.escape(keyword) + r"(?![a-z0-9])", target_lower):
            target_bonds.update(bond_types)

    _DIRECTION_KEYWORDS = {
        # Check explicit cleavage terms first.  Target descriptions commonly
        # say e.g. "hydrolysis (NOT synthesis)"; letting "synthesis" win
        # creates a false direction-mismatch warning for every hydrolase.
        # Matching is whole-word (\b..\b), so morphological variants (plural
        # "hydrolases", verb "hydrolyze") are listed explicitly rather than via a
        # broad stem, which would false-match unrelated words (e.g. "lys"->"lysine").
        "hydrolysis": "cleavage", "cleavage": "cleavage",
        "degradation": "cleavage", "hydrolase": "cleavage", "hydrolases": "cleavage",
        "hydrolyze": "cleavage", "hydrolyse": "cleavage",
        "hydrolyzes": "cleavage", "hydrolyses": "cleavage",
        "hydrolyzing": "cleavage", "hydrolysing": "cleavage",
        "hydrolyzed": "cleavage", "hydrolysed": "cleavage",
        "cleave": "cleavage", "cleaves": "cleavage", "cleaving": "cleavage",
        "cleaved": "cleavage",
        "degrade": "cleavage", "degrades": "cleavage", "degrading": "cleavage",
        "depolymerize": "cleavage", "depolymerise": "cleavage",
        "depolymerization": "cleavage", "depolymerisation": "cleavage",
        "depolymerase": "cleavage",
        "lysis": "cleavage", "lyase": "cleavage", "lyases": "cleavage",
        "decarboxylation": "cleavage", "decarboxylase": "cleavage", "decarboxylate": "cleavage",
        "dehydration": "cleavage", "dehydratase": "cleavage", "elimination": "cleavage",
        "deamination": "cleavage", "desulfurization": "cleavage",
        "dephosphorylation": "cleavage",
        "formation": "formation", "synthesis": "formation", "amidation": "formation",
        "ligation": "formation", "condensation": "formation",
        "esterification": "formation", "carboxylation": "formation", "carboxylase": "formation",
        "ligase": "formation", "ligases": "formation",
        "synthetase": "formation", "synthetases": "formation",
        "ligate": "formation", "ligates": "formation", "ligating": "formation",
        "transfer": "transfer", "transferase": "transfer", "transferases": "transfer",
        "phosphorylation": "transfer", "kinase": "transfer", "glycosylation": "transfer",
        "acylation": "transfer", "methylation": "transfer", "transamination": "transfer",
        "aminotransferase": "transfer", "transaminase": "transfer",
        "alkylation": "transfer", "prenylation": "transfer", "transesterification": "transfer",
        "oxidation": "redox", "reduction": "redox", "oxidoreductase": "redox",
        "oxidase": "redox", "reductase": "redox", "dehydrogenation": "redox",
        "dehydrogenase": "redox", "hydroxylation": "redox", "hydroxylase": "redox",
        "monooxygenase": "redox", "dioxygenase": "redox", "oxygenase": "redox",
        "desaturation": "redox", "peroxidase": "redox",
        "isomerization": "isomerization", "isomerisation": "isomerization",
        "isomerase": "isomerization", "isomerases": "isomerization",
        "racemization": "isomerization", "racemase": "isomerization",
        "epimerization": "isomerization", "epimerase": "isomerization",
        "mutase": "isomerization", "rearrangement": "isomerization",
    }
    for kw, direction in _DIRECTION_KEYWORDS.items():
        if re.search(r"\b" + re.escape(kw) + r"\b", target_lower):
            target_direction = direction
            break

    if not target_bonds and target_reaction_type.strip():
        logger.warning(
            "Target reaction type '%s' did not match any bond-type keywords. "
            "Bond-type validation will be skipped for this run.",
            target_reaction_type[:80],
        )

    return {
        "bond_types": sorted(target_bonds),
        "direction": target_direction,
    }


def filter_ec_prefixes_by_bond_type(
    ec_prefixes: list[str],
    reaction_text: str,
) -> list[str]:
    """Keep only EC prefixes whose bond type matches the target reaction.

    EC annotations are compatibility metadata, so this is a rejection filter:
    it discards prefixes whose bond chemistry or reaction direction contradicts
    the target. It never generates candidates. When the target reaction text
    yields no recognizable bond type, every prefix is returned unchanged.
    """
    target_info = extract_target_bond_type(reaction_text)
    target_bonds = set(target_info.get("bond_types", []))
    target_direction = target_info.get("direction")

    if not target_bonds:
        return ec_prefixes

    kept = []
    for prefix in ec_prefixes:
        parts = prefix.split(".")
        if len(parts) < 2:
            continue
        # Synthesize a fully qualified EC so the shared classifier can be
        # reused; only the class/subclass positions carry meaning here.
        synthetic_ec = f"{parts[0]}.{parts[1]}.0.0"
        chem = classify_reaction_chemistry([synthetic_ec], [])
        prefix_bonds = set(chem.get("bond_types", []))
        prefix_direction = chem.get("reaction_direction")

        if prefix_bonds & target_bonds:
            kept.append(prefix)
        elif target_direction and prefix_direction == target_direction:
            kept.append(prefix)

    if kept:
        logger.info("Bond-type filter kept EC prefixes: %s (from %s)", kept, ec_prefixes)
    else:
        logger.warning("Bond-type filter matched nothing; falling back to first 2 prefixes")
    return kept if kept else ec_prefixes[:2]


def canonical_bond_types(values) -> set[str]:
    """Compare descriptive and canonical bond labels in one vocabulary."""
    tokens=set()
    for value in values or []:
        if not value:continue
        text=str(value).strip().translate(str.maketrans({'–':'-','—':'-','−':'-'}))
        if re.fullmatch(r'[cnosp][-=][cnosp]h?',text,re.I):
            tokens.add(text.upper());continue
        mapped=extract_target_bond_type(text).get('bond_types') or []
        tokens.update(mapped or [text.lower()])
    return tokens


def check_bond_type_mismatch(
    enzyme_chem: dict,
    target_chem: dict,
) -> list[str]:
    """Compare enzyme's classified reaction chemistry against the target.

    Returns a list of weakness strings (may be empty if no mismatch detected).
    """
    warnings: list[str] = []

    enzyme_bonds = canonical_bond_types(enzyme_chem.get("bond_types", []))
    target_bonds = canonical_bond_types(target_chem.get("bond_types", []))
    enzyme_dir = enzyme_chem.get("reaction_direction")
    target_dir = target_chem.get("direction")

    if not enzyme_bonds or not target_bonds:
        return warnings

    expanded_enzyme = set(enzyme_bonds)
    expanded_target = set(target_bonds)
    if "amide" in expanded_target or "C-N" in expanded_target:
        expanded_target |= {"amide", "C-N"}
    if "amide" in expanded_enzyme or "C-N" in expanded_enzyme:
        expanded_enzyme |= {"amide", "C-N"}
    if "phosphoester" in expanded_target or "phosphodiester" in expanded_target:
        expanded_target |= {"phosphoester", "phosphodiester"}
    if "phosphoester" in expanded_enzyme or "phosphodiester" in expanded_enzyme:
        expanded_enzyme |= {"phosphoester", "phosphodiester"}
    if "C=O" in expanded_target or "C-OH" in expanded_target:
        expanded_target |= {"C=O", "C-OH"}
    if "C=O" in expanded_enzyme or "C-OH" in expanded_enzyme:
        expanded_enzyme |= {"C=O", "C-OH"}
    if "amino" in expanded_target or "C-N" in expanded_target:
        expanded_target |= {"amino", "C-N"}
    if "amino" in expanded_enzyme or "C-N" in expanded_enzyme:
        expanded_enzyme |= {"amino", "C-N"}

    if not (expanded_enzyme & expanded_target):
        enzyme_str = ", ".join(sorted(enzyme_bonds))
        target_str = ", ".join(sorted(target_bonds))
        warnings.append(
            f"BOND TYPE MISMATCH: enzyme's classified bond type "
            f"({enzyme_str}) differs from target ({target_str})"
        )
        contexts = enzyme_chem.get("bond_context", [])
        if contexts:
            warnings[-1] += f" — EC context: {contexts[0]}"

    if "peptide" in enzyme_bonds and "amide" in target_bonds:
        warnings.append(
            "SUBSTRATE CLASS NOTE: enzyme is classified as a peptide bond "
            "hydrolase (EC 3.4.*). Peptide bond recognition depends on amino "
            "acid side chains and polypeptide backbone geometry that may be "
            "absent in the target substrate."
        )

    if enzyme_dir and target_dir and enzyme_dir != target_dir:
        if (enzyme_dir, target_dir) in OPPOSITE_DIRECTIONS:
            warnings.append(
                f"REACTION DIRECTION MISMATCH: enzyme classified as "
                f"'{enzyme_dir}' but target requires '{target_dir}'"
            )

    return warnings


# --------------------------------------------------------------------------
# Property-based substrate comparison
# --------------------------------------------------------------------------

_STERIC_AXES = ("mw_similarity", "chain_length_similarity", "volume_similarity")
_CHEMICAL_AXES = ("functional_group_similarity", "tpsa_similarity", "logP_similarity")


def _asymmetric_size_accommodation(target_val: float, native_val: float) -> float:
    """Asymmetric steric accommodation in [0, 1].

    A larger native pocket (native >= target) can host a smaller target more
    readily than a smaller native pocket (native < target) can fit a bulkier
    target without steric clash.
    """
    if target_val <= 0 or native_val <= 0:
        return 0.0
    if native_val >= target_val:
        return round((target_val / native_val) ** 0.5, 3)
    return round(native_val / target_val, 3)


def whole_package_pair_fit(c: dict) -> float | None:
    """Physics-shaped fit in [0,1] for one (target → native) property comparison.

    STERIC/SHAPE resemblance uses the WORST of the size axes (preferring
    asymmetric pocket accommodation when present), capped when the native and
    target disagree on aromaticity/cyclicity; chemical resemblance uses the
    AVERAGE of its axes. These are molecular descriptors, not measurements of
    pocket size, binding or activity. The pair fit is the worst of {steric,
    chemical}.  Aggregates ONE (target → native) property comparison; the
    one-to-one pairing that produces those comparisons is shared across
    promotion and ranking via ``substrate_fit.assign_one_to_one``.  None when
    no axis resolved.
    """
    def valid(value):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1
    steric = []
    for asym_k, sym_k in (
        ("mw_accommodation", "mw_similarity"),
        ("volume_accommodation", "volume_similarity"),
        ("chain_length_similarity", "chain_length_similarity"),
    ):
        val = c.get(asym_k) if valid(c.get(asym_k)) else c.get(sym_k)
        if valid(val):
            steric.append(val)
    chem = [c[k] for k in _CHEMICAL_AXES if valid(c.get(k))]
    parts = []
    if steric:
        s = min(steric)
        if c.get("aromaticity_match") is False:
            s = min(s, 0.3)
        if c.get("cyclicity_match") is False:
            s = min(s, 0.5)
        parts.append(s)
    if chem:
        parts.append(sum(chem) / len(chem))
    return min(parts) if parts else None


def compare_substrate_properties(
    target_smi: str,
    native_smi: str,
    compute_props_fn,
) -> dict:
    """Compare two substrates by physicochemical properties.

    Returns a dict with property-level comparison. Scores are 0-1 where 1 = identical.
    """
    try:
        t_props = compute_props_fn(target_smi)
        n_props = compute_props_fn(native_smi)
    except Exception:
        return {}

    mw_t, mw_n = t_props.molecular_weight, n_props.molecular_weight
    mw_sim = min(mw_t, mw_n) / max(mw_t, mw_n) if max(mw_t, mw_n) > 0 else 0.0
    mw_accomm = _asymmetric_size_accommodation(mw_t, mw_n)

    cl_t, cl_n = t_props.longest_aliphatic_chain, n_props.longest_aliphatic_chain
    cl_diff = abs(cl_t - cl_n)
    cl_max = max(cl_t, cl_n, 1)
    cl_sim = max(0.0, 1.0 - cl_diff / cl_max)

    fg_t = set(t_props.functional_groups)
    fg_n = set(n_props.functional_groups)

    _fg_keys = (
        "num_carboxyl", "num_primary_amine", "num_secondary_amine",
        "num_tertiary_amine", "num_amide", "num_hydroxyl", "num_thiol",
        "num_ketone", "num_aldehyde", "num_ester", "num_ether",
        "num_epoxide", "num_phosphate", "num_sulfonate", "num_nitro",
        "num_nitrile", "num_imine", "num_guanidinium", "num_aromatic_ring",
    )
    fg_counts_t = {k.removeprefix("num_"): getattr(t_props, k, 0) for k in _fg_keys}
    fg_counts_n = {k.removeprefix("num_"): getattr(n_props, k, 0) for k in _fg_keys}

    # COUNT-aware functional-group similarity (Ruzicka / weighted Jaccard over the
    # per-group counts), NOT a binary set-Jaccard.  A set-Jaccard saturates near 0.5
    # whenever the native carries the target's reactive group plus one extra group
    # (e.g. one shared group + one extra -> 1/2), so it pinned nearly every
    # same-reaction candidate at ~0.5; since the accommodation bottleneck takes the
    # MIN across axes, that flat 0.5 capped every candidate and erased the
    # discriminating chain/size signal.  Counts keep the discrimination: a target
    # bearing N of a reactive group vs a native bearing N scores higher than vs a
    # native bearing only one, which is the partner-match difference the ranking
    # needs to separate a true structural analogue from a mere same-reaction enzyme.
    _num = sum(min(fg_counts_t[k], fg_counts_n[k]) for k in fg_counts_t)
    _den = sum(max(fg_counts_t[k], fg_counts_n[k]) for k in fg_counts_t)
    fg_sim = (_num / _den) if _den else 1.0

    logp_diff = abs(t_props.logP - n_props.logP)
    logp_sim = max(0.0, 1.0 - logp_diff / config.LOGP_PENALTY_DIVISOR)

    vol_t, vol_n = t_props.molecular_volume, n_props.molecular_volume
    vol_method_t = getattr(t_props, "molecular_volume_method", "unknown")
    vol_method_n = getattr(n_props, "molecular_volume_method", "unknown")
    vol_sim = (min(vol_t, vol_n) / max(vol_t, vol_n)
               if vol_method_t == vol_method_n == "3d_conformer" and max(vol_t, vol_n) > 0 else None)
    vol_accomm = (
        _asymmetric_size_accommodation(vol_t, vol_n)
        if vol_method_t == vol_method_n == "3d_conformer" and max(vol_t, vol_n) > 0
        else None
    )

    hbd_diff = abs(t_props.num_hbd - n_props.num_hbd)
    hba_diff = abs(t_props.num_hba - n_props.num_hba)

    rot_t, rot_n = t_props.num_rotatable_bonds, n_props.num_rotatable_bonds
    rot_diff = abs(rot_t - rot_n)

    tpsa_t, tpsa_n = t_props.tpsa, n_props.tpsa
    tpsa_sim = min(tpsa_t, tpsa_n) / max(tpsa_t, tpsa_n) if max(tpsa_t, tpsa_n) > 0 else 1.0

    charge_t = t_props.net_charge_ph8
    charge_n = n_props.net_charge_ph8

    arom_match = t_props.is_aromatic == n_props.is_aromatic
    cyclic_match = t_props.is_cyclic == n_props.is_cyclic

    return {
        "target_smiles": target_smi,
        "native_smiles": native_smi,
        "mw_target": round(mw_t, 1),
        "mw_native": round(mw_n, 1),
        "mw_similarity": round(mw_sim, 3),
        "mw_accommodation": mw_accomm,
        "volume_target": round(vol_t, 1),
        "volume_native": round(vol_n, 1),
        "volume_similarity": round(vol_sim, 3) if vol_sim is not None else None,
        "volume_accommodation": vol_accomm,
        "volume_method_target": vol_method_t,
        "volume_method_native": vol_method_n,
        "chain_length_target": cl_t,
        "chain_length_native": cl_n,
        "chain_length_similarity": round(cl_sim, 3),
        "rotatable_bonds_target": rot_t,
        "rotatable_bonds_native": rot_n,
        "rotatable_bonds_diff": rot_diff,
        "logP_similarity": round(logp_sim, 3),
        "tpsa_target": round(tpsa_t, 1),
        "tpsa_native": round(tpsa_n, 1),
        "tpsa_similarity": round(tpsa_sim, 3),
        "hbd_target": t_props.num_hbd,
        "hbd_native": n_props.num_hbd,
        "hbd_diff": hbd_diff,
        "hba_target": t_props.num_hba,
        "hba_native": n_props.num_hba,
        "hba_diff": hba_diff,
        "charge_ph8_target": charge_t,
        "charge_ph8_native": charge_n,
        "functional_groups_target": sorted(fg_t),
        "functional_groups_native": sorted(fg_n),
        "functional_group_similarity": round(fg_sim, 3),
        "functional_group_counts_target": fg_counts_t,
        "functional_group_counts_native": fg_counts_n,
        "aromaticity_match": arom_match,
        "cyclicity_match": cyclic_match,
        "target_is_aromatic": bool(t_props.is_aromatic),
        "native_is_aromatic": bool(n_props.is_aromatic),
        "target_is_cyclic": bool(t_props.is_cyclic),
        "native_is_cyclic": bool(n_props.is_cyclic),
    }


# --------------------------------------------------------------------------
# Nucleophile-class compatibility with the run's own target (deterministic)
# --------------------------------------------------------------------------
#
# A ligase can only form the target bond if the nucleophile functional group of
# its RECORDED reaction matches the nucleophile class of the target's own partner
# substrate(s).  The target side is read from the run's target-partner structures
# (never hard-coded here), so the same gate is correct for any query: a recorded
# thiol nucleophile is a conflict for a target whose partners carry no free thiol,
# and exactly right for one that does.
#
# Enzyme side, from the entry's recorded catalytic activity (preferred) or EC:
#   amido_donor_glutamine  glutamine is the recorded amido donor (EC 6.3.5.-)  -> ammonia nucleophile
#   thiol_or_CoA           free CoA / acyl-carrier thiol on the reactant side
#                          (EC 6.2.1.-, acid-thiol ligases)                      -> thiol nucleophile
#   ammonia                free NH3/NH4+ on the reactant side (EC 6.3.1.2)       -> ammonia nucleophile
#   no_conflict_recorded   a recorded reaction exists and none of the above
#   unknown                nothing recorded: no action (absence is not evidence)
#
# Action when the nucleophile class is absent from the target's partner classes:
# amido-donor / thiol -> exclude (kept, with the reason, in excluded_candidates.csv);
# free ammonia -> review + demote only, because that annotation is often transferred
# by similarity.  If the target's nucleophile classes cannot be resolved, no action.
# Keyed on recorded evidence only, never on family or fold names.

PARTNER_EXCLUDE = frozenset({"amido_donor_glutamine", "thiol_or_CoA"})
PARTNER_REVIEW = frozenset({"ammonia"})
_NUCLEOPHILE_OF_CLASS = {"amido_donor_glutamine": "ammonia", "ammonia": "ammonia", "thiol_or_CoA": "thiol"}

_AMMONIA_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:NH3|NH4(?:\(\+\)|\+)?|ammonia|ammonium)(?![A-Za-z0-9])", re.IGNORECASE
)
_GLUTAMINE_RE = re.compile(r"(?<![A-Za-z0-9])(?:L-)?glutamine(?![A-Za-z0-9])", re.IGNORECASE)
_GLUTAMATE_RE = re.compile(r"(?<![A-Za-z0-9])(?:L-)?glutamate(?![A-Za-z0-9])", re.IGNORECASE)
# Free CoA / ACP only: "<acyl>-CoA" is preceded by '-' and is excluded, so acyl-CoA
# donors (whose CoA is a product) are not read as a thiol nucleophile.
_FREE_COA_RE = re.compile(
    r"(?<![-\w])(?:CoA|coenzyme A)(?![-\w])|\bholo-\[[^\]]*\]|(?<![-\w])\[acp\]|\bACP\b", re.IGNORECASE
)
_ATP_RE = re.compile(r"\bATP\b")
_EC_AMIDO_DONOR_RE = re.compile(r"^\s*6\.3\.5\.")
_EC_THIOL_LIGASE_RE = re.compile(r"^\s*6\.2\.1\.")
_EC_AMMONIA_LIGASE_RE = re.compile(r"^\s*6\.3\.1\.2\s*$")
_PARTNER_SEVERITY = {"amido_donor_glutamine": 3, "thiol_or_CoA": 3, "ammonia": 2}


def _classify_partner_equation(equation: str) -> str | None:
    """Class of one recorded equation, judged on its REACTANT side only."""
    sides = _reaction_sides(str(equation))
    if not sides:
        return None
    reactants, products = sides
    if _GLUTAMINE_RE.search(reactants) and _GLUTAMATE_RE.search(products):
        return "amido_donor_glutamine"
    if _ATP_RE.search(reactants) and _FREE_COA_RE.search(reactants):
        return "thiol_or_CoA"
    if _AMMONIA_RE.search(reactants):
        return "ammonia"
    return "no_conflict_recorded"


def classify_nucleophile_partner(
    catalytic_activities: list[str] | None,
    ec_numbers: list[str] | None = None,
) -> dict:
    """Classify the nucleophile an enzyme is RECORDED to use (target-independent).

    Returns ``{"partner_class", "basis", "evidence", "action"}``; ``action`` is what
    follows IF the target's partners carry a different nucleophile class (see
    :func:`evaluate_partner_gate`, which applies the target).

    Recorded equations decide first.  If any equation shows no conflict the entry is
    ``no_conflict_recorded`` (a promiscuous entry with one usable reaction is never
    excluded because it has another); otherwise the most severe class wins.  EC
    numbers are consulted only when no equation decided the class.
    """
    equations = [str(e) for e in (catalytic_activities or []) if str(e).strip()]
    per_equation = [(_classify_partner_equation(e), e) for e in equations]
    per_equation = [(c, e) for c, e in per_equation if c]

    if any(c == "no_conflict_recorded" for c, _ in per_equation):
        evidence = next(e for c, e in per_equation if c == "no_conflict_recorded")
        return {"partner_class": "no_conflict_recorded", "basis": "recorded_reaction",
                "evidence": evidence, "action": "none"}

    flagged = [(c, e) for c, e in per_equation if c in _PARTNER_SEVERITY]
    if flagged:
        cls, evidence = max(flagged, key=lambda item: _PARTNER_SEVERITY[item[0]])
        return {"partner_class": cls, "basis": "recorded_reaction", "evidence": evidence,
                "action": "exclude" if cls in PARTNER_EXCLUDE else "review_demote"}

    for ec in ec_numbers or []:
        ec = str(ec)
        if _EC_AMIDO_DONOR_RE.match(ec):
            return {"partner_class": "amido_donor_glutamine", "basis": "EC", "evidence": f"EC {ec}",
                    "action": "exclude"}
        if _EC_THIOL_LIGASE_RE.match(ec):
            return {"partner_class": "thiol_or_CoA", "basis": "EC", "evidence": f"EC {ec}",
                    "action": "exclude"}
        if _EC_AMMONIA_LIGASE_RE.match(ec):
            return {"partner_class": "ammonia", "basis": "EC", "evidence": f"EC {ec}",
                    "action": "review_demote"}

    return {"partner_class": "unknown", "basis": "none", "evidence": "", "action": "none"}


def target_nucleophile_classes(target_smiles: list[str] | None) -> set[str]:
    """Nucleophile functional-group classes present among the target's partner structures.

    ``ammonia`` (N with no carbon neighbour), ``alkylamine`` (non-amide N with an H
    and a carbon neighbour), ``thiol`` (S-H).  Unparseable structures are skipped, so
    an unresolved target yields an empty set (the gate then takes no action).
    """
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover - rdkit is a hard dependency elsewhere
        return set()
    classes: set[str] = set()
    for smi in target_smiles or []:
        mol = Chem.MolFromSmiles(str(smi)) if smi else None
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            if z == 16 and atom.GetTotalNumHs() >= 1:
                classes.add("thiol")
            elif z == 7 and not atom.GetIsAromatic():
                neighbours = list(atom.GetNeighbors())
                carbons = [n for n in neighbours if n.GetAtomicNum() == 6]
                acylated = any(
                    b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(c).GetAtomicNum() in (8, 16)
                    for c in carbons for b in c.GetBonds()
                )
                if acylated:
                    continue
                if not neighbours and atom.GetTotalNumHs() >= 3:
                    classes.add("ammonia")
                elif carbons and atom.GetTotalNumHs() >= 1:
                    classes.add("alkylamine")
    return classes


def candidate_target_smiles(data: dict) -> list[str]:
    """Target partner structures already attached to an evaluation (no new lookups)."""
    out: list[str] = []
    comparisons = ((data or {}).get("substrate_similarity") or {}).get("property_comparisons") or []
    for item in comparisons:
        smi = item.get("target_smiles") if isinstance(item, dict) else None
        if smi and smi not in out:
            out.append(smi)
    return out


def evaluate_partner_gate(
    catalytic_activities: list[str] | None,
    ec_numbers: list[str] | None,
    target_smiles: list[str] | None,
) -> dict:
    """Recorded nucleophile class judged against the target's own partner classes."""
    gate = classify_nucleophile_partner(catalytic_activities, ec_numbers)
    target_classes = target_nucleophile_classes(target_smiles)
    gate["target_nucleophiles"] = sorted(target_classes)
    nucleophile = _NUCLEOPHILE_OF_CLASS.get(gate["partner_class"])
    if gate["action"] != "none":
        if not nucleophile or not target_classes:
            gate["action"] = "none"
            gate["note"] = "target nucleophile class unresolved: no action"
        elif nucleophile in target_classes:
            gate["action"] = "none"
            gate["note"] = "recorded nucleophile class matches a target partner"
    gate["nucleophile"] = nucleophile
    return gate


def evaluate_partner_gate_for_candidate(data: dict) -> dict:
    """:func:`evaluate_partner_gate` for one evaluation record."""
    return evaluate_partner_gate(
        (data or {}).get("catalytic_activities"), (data or {}).get("ec_numbers"),
        candidate_target_smiles(data),
    )


def partner_gate_reason(gate: dict) -> str:
    """One-line human reason for a non-trivial gate result."""
    cls = gate.get("partner_class")
    ev = gate.get("evidence") or ""
    targets = ", ".join(gate.get("target_nucleophiles") or []) or "unresolved"
    nucleophile = gate.get("nucleophile") or "?"
    if cls == "amido_donor_glutamine":
        return (f"Glutamine is the recorded amido donor ({ev}): the nucleophile is {nucleophile}, absent from the "
                f"target's partner classes ({targets}).")
    if cls == "thiol_or_CoA":
        return (f"A free CoA/ACP thiol is the recorded nucleophile ({ev}); the target's partner classes are "
                f"{targets}.")
    if cls == "ammonia":
        return (f"Free ammonia/ammonium is the recorded nucleophile ({ev}); the target's partner classes are "
                f"{targets}. Review: such an annotation is often transferred by similarity.")
    return ""
