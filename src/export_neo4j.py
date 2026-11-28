# export_neo4j.py — loads a built knowledge graph into Neo4j and runs Cypher quality checks.
#
# Every node becomes (:Entity {kb, name, entity_type, description, ontology_iri}) with an extra
# label for its class (:Concept, :Theorem, :Method, :Example). Every edge becomes a relationship
# :REQUIRES / :USES / :BROADER / :EXAMPLE_OF / :RELATED_TO / :RELATED with the property
# `directed` (false when the description does not say which way the edge goes; Neo4j stores
# every relationship with a direction, so such edges keep an arbitrary one).
# Several knowledge bases live side by side in one database, separated by the `kb` property.
#
# Connection: NEO4J_URI (default bolt://localhost:7687), NEO4J_USER (default neo4j),
# NEO4J_PASSWORD — in .env or the environment.
#
#   python src/export_neo4j.py rag_storage/ontology_norm_text            load (replaces this kb) + checks
#   python src/export_neo4j.py rag_storage/baseline_text --checks-only   checks of an already loaded kb
#   python src/export_neo4j.py --cypher                                  print the check queries
import argparse
import json
import os
from pathlib import Path

from config import RESULTS_DIR, STORAGE_DIR
from kg_export import extract, load_graph

REL_LABEL = {"requires": "REQUIRES", "uses": "USES", "broader": "BROADER",
             "example_of": "EXAMPLE_OF", "related_to": "RELATED_TO", "related": "RELATED"}

# name -> (description, Cypher). Every query takes the parameter $kb and returns rows.
CHECKS = {
    "nodes_by_class": ("Number of entities by class",
        "MATCH (n:Entity {kb: $kb}) RETURN coalesce(n.cls, 'other') AS class, count(*) AS n ORDER BY n DESC"),
    "relationships_by_type": ("Number of relationships by type (directed / undirected)",
        "MATCH (:Entity {kb: $kb})-[r]->(:Entity {kb: $kb}) "
        "RETURN type(r) AS type, sum(CASE WHEN r.directed THEN 1 ELSE 0 END) AS directed, "
        "sum(CASE WHEN r.directed THEN 0 ELSE 1 END) AS undirected ORDER BY type"),
    "isolated_nodes": ("Entities without relationships",
        "MATCH (n:Entity {kb: $kb}) WHERE NOT (n)--() RETURN count(n) AS n"),
    "case_duplicates": ("Names that differ only in case or surrounding spaces",
        "MATCH (n:Entity {kb: $kb}) WITH toLower(trim(n.name)) AS key, collect(n.name) AS names "
        "WHERE size(names) > 1 RETURN key, names ORDER BY key"),
    "uses_schema_violations": ("Directed USES whose source is not a theorem or method or whose target is not a concept (S3)",
        "MATCH (a:Entity {kb: $kb})-[r:USES {directed: true}]->(b:Entity) "
        "WHERE NOT (a:Theorem OR a:Method) OR NOT b:Concept "
        "RETURN a.name AS source, coalesce(a.cls, a.entity_type) AS source_class, "
        "b.name AS target, coalesce(b.cls, b.entity_type) AS target_class ORDER BY source, target"),
    "requires_target_not_knowledge": ("Directed REQUIRES whose target is not a concept, theorem or method (S3)",
        "MATCH (a:Entity {kb: $kb})-[r:REQUIRES {directed: true}]->(b:Entity) "
        "WHERE NOT (b:Concept OR b:Theorem OR b:Method) "
        "RETURN a.name AS source, b.name AS target, coalesce(b.cls, b.entity_type) AS target_class"),
    "requires_cycles": ("Entities that lie on a cycle of directed REQUIRES (S5)",
        "MATCH (a:Entity {kb: $kb}) WHERE EXISTS { MATCH (a)-[:REQUIRES*1..10 {directed: true}]->(a) } "
        "RETURN a.name AS name ORDER BY name"),
    "requires_duplicates_broader": ("REQUIRES that duplicates BROADER between the same entities (S6)",
        "MATCH (a:Entity {kb: $kb})-[:REQUIRES {directed: true}]->(b), (a)-[:BROADER {directed: true}]->(b) "
        "RETURN a.name AS source, b.name AS target"),
    "top_degree": ("Entities with the most relationships",
        "MATCH (n:Entity {kb: $kb}) RETURN n.name AS name, COUNT { (n)--() } AS degree ORDER BY degree DESC LIMIT 10"),
}


def rows_for_load(nodes: dict, facts: list, kb: str):
    node_rows = [{"kb": kb, "name": n.name, "entity_type": n.entity_type, "cls": n.cls,
                  "iri": n.iri, "description": n.description} for n in nodes.values()]
    rel_rows = {}
    for f in facts:
        rel_rows.setdefault(REL_LABEL[f.rel], []).append(
            {"source": f.source, "target": f.target, "directed": f.directed,
             "keywords": f.keywords, "description": f.description})
    return node_rows, rel_rows


def load(session, kb: str, node_rows: list, rel_rows: dict):
    session.run("CREATE INDEX entity_kb_name IF NOT EXISTS FOR (n:Entity) ON (n.kb, n.name)")
    session.run("MATCH (n:Entity {kb: $kb}) DETACH DELETE n", kb=kb)
    session.run("UNWIND $rows AS r CREATE (n:Entity) SET n = r", rows=node_rows)
    for label in ("Concept", "Theorem", "Method", "Example"):
        session.run(f"MATCH (n:Entity {{kb: $kb, cls: '{label}'}}) SET n:{label}", kb=kb)
    for rel, rows in rel_rows.items():                  # relationship types cannot be parameters
        session.run(f"UNWIND $rows AS r MATCH (a:Entity {{kb: $kb, name: r.source}}), "
                    f"(b:Entity {{kb: $kb, name: r.target}}) "
                    f"CREATE (a)-[:{rel} {{directed: r.directed, keywords: r.keywords, description: r.description}}]->(b)",
                    rows=rows, kb=kb)


def run_checks(session, kb: str) -> dict:
    return {name: [dict(r) for r in session.run(q, kb=kb)] for name, (_, q) in CHECKS.items()}


def summary(res: dict) -> dict:
    count = lambda k: res[k][0]["n"] if res[k] and "n" in res[k][0] else len(res[k])
    return {"isolated_nodes": count("isolated_nodes"), "case_duplicates": len(res["case_duplicates"]),
            "uses_schema_violations": len(res["uses_schema_violations"]),
            "requires_target_not_knowledge": len(res["requires_target_not_knowledge"]),
            "nodes_on_requires_cycles": len(res["requires_cycles"]),
            "requires_duplicates_broader": len(res["requires_duplicates_broader"])}


def driver():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    from config import ROOT
    load_dotenv(ROOT / ".env")
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user, password = os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("Set NEO4J_PASSWORD (and NEO4J_URI / NEO4J_USER if not default) in .env")
    return GraphDatabase.driver(uri, auth=(user, password))


def main(argv=None):
    p = argparse.ArgumentParser(description="Load a knowledge graph into Neo4j and run Cypher checks")
    p.add_argument("kb", nargs="?", type=Path, default=STORAGE_DIR / "ontology_norm_text")
    p.add_argument("--checks-only", action="store_true", help="do not reload, only run the checks")
    p.add_argument("--cypher", action="store_true", help="print the check queries and exit")
    args = p.parse_args(argv)

    if args.cypher:
        for name, (desc, q) in CHECKS.items():
            print(f"// {name}: {desc}\n{q.replace('$kb', repr(args.kb.name))};\n")
        return None

    kb = args.kb.name
    with driver() as drv, drv.session() as session:
        if not args.checks_only:
            nodes, facts = extract(load_graph(args.kb))
            node_rows, rel_rows = rows_for_load(nodes, facts, kb)
            load(session, kb, node_rows, rel_rows)
            print(f"Loaded {kb}: {len(node_rows)} entities, {sum(map(len, rel_rows.values()))} relationships")
        res = run_checks(session, kb)

    out = {"kb": kb, "summary": summary(res), "checks": res}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"neo4j_checks_{kb}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Cypher checks ({kb}) ===")
    for name, (desc, _) in CHECKS.items():
        rows = res[name]
        print(f"\n{desc}:")
        for r in rows[:8]:
            print("  " + ", ".join(f"{k}={v}" for k, v in r.items()))
        if len(rows) > 8:
            print(f"  ... {len(rows)} rows in total")
    print("\nSummary: " + ", ".join(f"{k} {v}" for k, v in out["summary"].items()))
    print(f"Full results: {path}")
    return out


if __name__ == "__main__":
    main()
