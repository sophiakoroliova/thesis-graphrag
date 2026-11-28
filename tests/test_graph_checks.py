# Offline tests for the graph export, SHACL validation and Neo4j load rows (no storage, no server).
import networkx as nx
import pytest

from export_neo4j import CHECKS, REL_LABEL, rows_for_load, summary
from kg_export import extract


def make_graph():
    G = nx.Graph()
    for n, t in [("Basis", "concept"), ("Span", "concept"), ("Determinant", "concept"),
                 ("Cramer's Rule", "theorem"), ("Row Reduction Algorithm", "method"),
                 ("Example 3 Matrix", "example"), ("Area of a Parallelogram", "concept")]:
        G.add_node(n, entity_type=t, description=f"{n} description")
    # a prerequisite cycle Basis -> Span -> Determinant -> Basis
    G.add_edge("Basis", "Span", keywords="requires", description="Basis requires Span.")
    G.add_edge("Span", "Determinant", keywords="requires", description="Span requires Determinant.")
    G.add_edge("Determinant", "Basis", keywords="requires", description="Determinant requires Basis.")
    # admissible uses, and a uses edge that violates the schema (concept -> method)
    G.add_edge("Cramer's Rule", "Determinant", keywords="uses", description="Cramer's Rule uses Determinant.")
    G.add_edge("Span", "Row Reduction Algorithm", keywords="uses", description="Span uses Row Reduction Algorithm.")
    # direction not stated, untyped edge
    G.add_edge("Example 3 Matrix", "Basis", keywords="example_of", description="Both appear in Section 4.3.")
    G.add_edge("Area of a Parallelogram", "Determinant", keywords="geometry", description="related")
    return G


def test_extract_classes_iris_and_directions():
    nodes, facts = extract(make_graph())
    assert nodes["Basis"].cls == "Concept" and nodes["Basis"].iri
    assert nodes["Cramer's Rule"].cls == "Theorem"
    assert nodes["Example 3 Matrix"].cls == "Example" and nodes["Example 3 Matrix"].iri is None
    by_pair = {frozenset((f.source, f.target)): f for f in facts}
    f = by_pair[frozenset(("Span", "Row Reduction Algorithm"))]
    assert (f.source, f.target, f.rel, f.directed) == ("Span", "Row Reduction Algorithm", "uses", True)
    assert not by_pair[frozenset(("Example 3 Matrix", "Basis"))].directed
    assert by_pair[frozenset(("Area of a Parallelogram", "Determinant"))].rel == "related"


def test_shacl_finds_uses_violation_and_cycle():
    pytest.importorskip("pyshacl")
    from validate_shacl import to_rdf, validate

    data, stats = to_rdf(*extract(make_graph()))
    assert stats["requires: exported"] == 3 and stats["example_of: direction unknown"] == 1
    res = validate(data)
    assert not res["conforms"]
    assert {r["focus"] for r in res["results"] if r["shape"] == "S5 cycle"} == {"Basis", "Span", "Determinant"}
    uses = [r for r in res["results"] if r["shape"] == "S3 uses"]
    assert uses and {r["focus"] for r in uses} == {"Span"}           # Cramer's Rule -> Determinant is fine


def test_shacl_conforms_without_violations():
    pytest.importorskip("pyshacl")
    from validate_shacl import to_rdf, validate

    G = make_graph()
    G.remove_edge("Determinant", "Basis")
    G.remove_edge("Span", "Row Reduction Algorithm")
    assert validate(to_rdf(*extract(G))[0])["conforms"]


def test_neo4j_rows_and_summary():
    nodes, facts = extract(make_graph())
    node_rows, rel_rows = rows_for_load(nodes, facts, "kb_test")
    assert len(node_rows) == 7 and all(r["kb"] == "kb_test" for r in node_rows)
    assert set(rel_rows) <= set(REL_LABEL.values()) and len(rel_rows["REQUIRES"]) == 3
    assert all("$kb" in q for _, q in CHECKS.values())
    fake = {k: [] for k in CHECKS}
    fake["isolated_nodes"] = [{"n": 2}]
    fake["requires_cycles"] = [{"name": "Basis"}, {"name": "Span"}]
    s = summary(fake)
    assert s["isolated_nodes"] == 2 and s["nodes_on_requires_cycles"] == 2
