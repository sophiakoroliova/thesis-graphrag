# validate_shacl.py — checks a built knowledge graph against the SHACL shapes of the ontology.
#
# The graph is exported to RDF (edu: classes, edu:requires / edu:uses / skos:broader /
# edu:exampleOf / edu:relatedTo) and validated with pySHACL against the shapes of
# ontology/la-shapes.ttl that concern the graph itself:
#   S3  requires points to a knowledge element; uses goes from a theorem or method to a concept
#   S5  the prerequisite graph (requires) has no cycles
#   S6  a prerequisite does not duplicate skos:broader (warning)
# The shapes about the ontology's own data (labels, topics, definitions: S1, S2, S4) are not
# applied: the graph does not contain that data.
#
# Only directed facts take part: an edge whose description does not say which way it goes cannot
# be checked against domain and range, so it is counted but not exported. No RDFS inference is run,
# so the range of edu:uses cannot silently "repair" a violation by retyping its target.
#
#   python src/validate_shacl.py rag_storage/ontology_norm_text
#   python src/validate_shacl.py rag_storage/ontology_norm_schema_text --ttl     + save the RDF graph
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, URIRef
from rdflib.collection import Collection
from rdflib.namespace import SKOS

from config import RESULTS_DIR, STORAGE_DIR
from kg_export import extract, load_graph

EDU = Namespace("http://example.org/edu#")
EDS = Namespace("http://example.org/edu-shapes#")
SH = Namespace("http://www.w3.org/ns/shacl#")
KB = Namespace("http://example.org/kb/")
SHAPES_FILE = Path(__file__).resolve().parent.parent / "ontology" / "la-shapes.ttl"

PREDICATE = {"requires": EDU.requires, "uses": EDU.uses, "broader": SKOS.broader,
             "example_of": EDU.exampleOf, "related_to": EDU.relatedTo}
GRAPH_SHAPES = {EDS.UsesShape: "S3 uses", EDS.AcyclicPrerequisitesShape: "S5 cycle",
                EDS.PrerequisiteNotBroaderShape: "S6 requires = broader"}


def node_iri(name: str) -> URIRef:
    return KB[quote(name.strip().replace(" ", "_"), safe="")]


def to_rdf(nodes: dict, facts: list) -> tuple[Graph, dict]:
    g = Graph()
    g.bind("edu", EDU), g.bind("skos", SKOS), g.bind("kb", KB)
    for n in nodes.values():
        s = node_iri(n.name)
        g.add((s, RDFS.label, Literal(n.name)))
        if n.cls:
            g.add((s, RDF.type, EDU[n.cls]))
            if n.cls != "Example":
                g.add((s, RDF.type, EDU.KnowledgeElement))
        if n.iri:
            g.add((s, SKOS.exactMatch, URIRef(n.iri)))
    stats = Counter()
    for f in facts:
        p = PREDICATE.get(f.rel)
        if p is None:
            stats["untyped"] += 1
            continue
        if not f.directed:
            stats[f"{f.rel}: direction unknown"] += 1
            continue
        stats[f"{f.rel}: exported"] += 1
        g.add((node_iri(f.source), p, node_iri(f.target)))
    return g, dict(stats)


def graph_shapes() -> Graph:
    """The shapes of la-shapes.ttl that apply to a built graph (S3, S5, S6)."""
    src = Graph().parse(SHAPES_FILE)
    out = Graph()
    for prefix, ns in src.namespaces():
        out.bind(prefix, ns)

    def copy(node):                                   # concise bounded description
        for p, o in src.predicate_objects(node):
            out.add((node, p, o))
            if isinstance(o, BNode):
                copy(o)

    for shape in GRAPH_SHAPES:
        copy(shape)
    # S3 for requires: the property shape of KnowledgeElementShape, without the S1 constraints
    ke, prop = EDS.KnowledgeElementRequiresShape, BNode()
    out.add((ke, RDF.type, SH.NodeShape))
    out.add((ke, SH.targetSubjectsOf, EDU.requires))
    out.add((ke, SH.property, prop))
    out.add((prop, SH.path, EDU.requires))
    out.add((prop, SH["class"], EDU.KnowledgeElement))
    out.add((prop, SH.message, Literal("S3: requires must point to a knowledge element")))
    return out


def shape_name(source_shape, shapes: Graph) -> str:
    if source_shape in GRAPH_SHAPES:
        return GRAPH_SHAPES[source_shape]
    if source_shape == EDS.KnowledgeElementRequiresShape:
        return "S3 requires"
    for parent in shapes.subjects(SH.property, source_shape):      # a property shape of a node shape
        return shape_name(parent, shapes)
    return str(source_shape)


def validate(data: Graph) -> dict:
    from pyshacl import validate as shacl_validate

    shapes = graph_shapes()
    conforms, report, _ = shacl_validate(data, shacl_graph=shapes, inference="none", advanced=True)
    results = []
    for r in report.subjects(RDF.type, SH.ValidationResult):
        focus = report.value(r, SH.focusNode)
        value = report.value(r, SH.value)
        results.append({
            "shape": shape_name(report.value(r, SH.sourceShape), shapes),
            "severity": str(report.value(r, SH.resultSeverity)).rsplit("#", 1)[-1],
            "focus": str(data.value(focus, RDFS.label) or focus),
            "value": str(data.value(value, RDFS.label) or value) if value is not None else None,
        })
    by_shape = Counter(r["shape"] for r in results)
    return {"conforms": conforms, "violations": len([r for r in results if r["severity"] == "Violation"]),
            "warnings": len([r for r in results if r["severity"] == "Warning"]),
            "by_shape": dict(sorted(by_shape.items())), "results": sorted(results, key=lambda r: (r["shape"], r["focus"]))}


def main(argv=None):
    p = argparse.ArgumentParser(description="Validate a knowledge graph against the ontology's SHACL shapes")
    p.add_argument("kb", nargs="?", type=Path, default=STORAGE_DIR / "ontology_norm_text")
    p.add_argument("--ttl", action="store_true", help="also save the exported RDF graph (Turtle)")
    args = p.parse_args(argv)

    nodes, facts = extract(load_graph(args.kb))
    data, stats = to_rdf(nodes, facts)
    res = validate(data)
    res = {"kb": args.kb.name, "triples": len(data), "facts": stats, **res}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"shacl_{args.kb.name}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.ttl:
        ttl = RESULTS_DIR / f"graph_{args.kb.name}.ttl"
        data.serialize(ttl, format="turtle")
        print(f"RDF graph: {ttl}")

    print(f"=== SHACL validation ({args.kb.name}) ===")
    print(f"Triples: {len(data)}; facts: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))
    print(f"Conforms: {res['conforms']}; violations: {res['violations']}; warnings: {res['warnings']}")
    for shape, n in res["by_shape"].items():
        print(f"  {shape}: {n}")
        for r in [r for r in res["results"] if r["shape"] == shape][:5]:
            print(f"      {r['focus']}" + (f" -> {r['value']}" if r["value"] else ""))
    print(f"\nFull results: {out}")
    return res


if __name__ == "__main__":
    main()
