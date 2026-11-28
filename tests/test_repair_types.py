# Offline tests for the schema-based repair of relation types (no storage, no API calls).
from pathlib import Path

import networkx as nx

from eval_relations import direction, edge_types
from repair_types import default_output, plan_repairs, relabel_keywords, uses_admissible


def make_graph():
    G = nx.Graph()
    G.add_node("Basis", entity_type="concept")
    G.add_node("Augmented Matrix", entity_type="concept")
    G.add_node("Adjugate", entity_type="concept")
    G.add_node("Cramer's Rule", entity_type="theorem")
    G.add_node("Row Reduction Algorithm", entity_type="method")
    G.add_node("Cofactor Expansion", entity_type="method")
    G.add_node("Example 3 Matrix", entity_type="example")
    # Concept uses Concept: violates the schema in both directions -> requires
    G.add_edge("Adjugate", "Basis", keywords="uses, construction",
               description="Adjugate uses the basis of the space.")
    # Theorem uses Concept: admissible -> untouched
    G.add_edge("Cramer's Rule", "Adjugate", keywords="uses", description="Cramer's Rule uses the adjugate.")
    # Method uses Method: range must be a Concept -> requires; direction stated backwards
    G.add_edge("Row Reduction Algorithm", "Cofactor Expansion", keywords="uses",
               description="Row Reduction Algorithm is used in Cofactor Expansion.")
    # Concept-Concept 'uses' without a stated direction
    G.add_edge("Augmented Matrix", "Basis", keywords="uses", description="Both appear in Section 1.2.")
    # an example endpoint is not a knowledge element -> untouched
    G.add_edge("Example 3 Matrix", "Basis", keywords="uses", description="Example 3 Matrix uses Basis.")
    # already requires -> untouched
    G.add_edge("Augmented Matrix", "Row Reduction Algorithm", keywords="requires",
               description="Row Reduction Algorithm requires Augmented Matrix.")
    return G


def test_admissible_only_from_theorem_or_method_to_concept():
    assert uses_admissible("theorem", "concept") and uses_admissible("concept", "method")
    assert not uses_admissible("concept", "concept")
    assert not uses_admissible("method", "method")
    assert not uses_admissible("theorem", "theorem")


def test_relabel_keywords_replaces_uses_and_deduplicates():
    assert relabel_keywords("uses, construction") == "requires, construction"
    assert relabel_keywords("requires, Uses") == "requires"


def test_plan_relabels_only_schema_violations():
    plan = {frozenset((r["source"], r["target"])): r for r in plan_repairs(make_graph())}
    assert set(plan) == {frozenset(("Adjugate", "Basis")),
                         frozenset(("Row Reduction Algorithm", "Cofactor Expansion")),
                         frozenset(("Augmented Matrix", "Basis"))}
    assert plan[frozenset(("Adjugate", "Basis"))]["direction"] == ["Adjugate", "Basis"]
    assert plan[frozenset(("Row Reduction Algorithm", "Cofactor Expansion"))]["direction"] == \
        ["Cofactor Expansion", "Row Reduction Algorithm"]
    assert plan[frozenset(("Augmented Matrix", "Basis"))]["direction"] is None


def test_repaired_edge_is_read_as_directed_requires():
    r = next(r for r in plan_repairs(make_graph()) if r["source"] in {"Adjugate", "Basis"})
    assert edge_types({"keywords": r["keywords_to"]}) == {"requires"}
    assert direction(r["source"], r["target"], "requires", r["description"]) == ("Adjugate", "Basis")


def test_default_output_name():
    assert default_output(Path("rag_storage/ontology_norm_text")).name == "ontology_norm_schema_text"
