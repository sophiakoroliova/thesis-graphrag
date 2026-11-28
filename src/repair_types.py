# repair_types.py — schema-based repair of relation types (step after normalisation).
#
# In the ontology `uses` is only defined from a Theorem or Method to a Concept
# (rdfs:domain Theorem ∪ Method, rdfs:range Concept), while `requires` links any two
# knowledge elements. The extractor often writes "Concept uses Concept"; such an edge
# violates the schema in both directions, and the only ontology relation that fits it is
# `requires`. This step relabels exactly those edges:
#
#   * an edge typed `uses` whose endpoints are both knowledge elements (concept / theorem /
#     method) and for which NEITHER direction satisfies the domain/range of `uses`
#     -> `uses` is replaced by `requires` in its keywords;
#   * if the description states the direction ("A uses B", "B is used in A"), the sentence
#     "A requires B." is appended so the direction stays explicit after relabelling.
#
# Only the schema (classes and domain/range of two relations) is used — never the ontology's
# relations, which remain the gold standard. Node classes come from the ontology for nodes that
# match an ontology label, otherwise from the node's entity_type.
#
#   python src/repair_types.py                                    dry run on rag_storage/ontology_norm_text
#   python src/repair_types.py --run                              -> rag_storage/ontology_norm_schema_text
#   python src/repair_types.py rag_storage/ontology_text --run
#
# Edited relations are re-embedded by LightRAG (a few embedding calls, well under one cent).
import argparse
import asyncio
import json
import shutil
from pathlib import Path

import networkx as nx

from config import STORAGE_DIR, RESULTS_DIR
from eval_relations import direction, edge_types
from ontology import load_ontology

KNOWLEDGE = {"concept", "theorem", "method"}
USES_DOMAIN, USES_RANGE = {"theorem", "method"}, {"concept"}


def default_output(kb: Path) -> Path:
    name = kb.name[:-5] + "_schema_text" if kb.name.endswith("_text") else kb.name + "_schema"
    return kb.parent / name


def node_classes(G: nx.Graph, onto) -> dict:
    index = onto.label_index()
    out = {}
    for n, d in G.nodes(data=True):
        el = index.get(n.strip().lower())
        cls = el.cls.lower() if el is not None else (d.get("entity_type") or "").strip().lower()
        if cls in KNOWLEDGE:
            out[n] = cls
    return out


def uses_admissible(cu: str, cv: str) -> bool:
    return (cu in USES_DOMAIN and cv in USES_RANGE) or (cv in USES_DOMAIN and cu in USES_RANGE)


def relabel_keywords(keywords: str) -> str:
    kws = [k.strip() for k in (keywords or "").split(",") if k.strip()]
    out = []
    for k in kws:
        k = "requires" if k.lower() == "uses" else k
        if k.lower() not in {x.lower() for x in out}:
            out.append(k)
    return ", ".join(out)


def plan_repairs(G: nx.Graph, onto=None) -> list:
    """Edges to relabel uses -> requires. Pure function: no storage access, no API calls."""
    onto = onto or load_ontology()
    cls = node_classes(G, onto)
    index = onto.label_index()

    def aliases(n):
        el = index.get(n.strip().lower())
        return el.all_labels if el is not None else ()

    repairs = []
    for u, v, d in G.edges(data=True):
        if "uses" not in edge_types(d) or u not in cls or v not in cls:
            continue
        if uses_admissible(cls[u], cls[v]):
            continue
        desc = d.get("description") or ""
        st = direction(u, v, "uses", desc, aliases(u), aliases(v))
        new_desc = desc + (f"<SEP>{st[0]} requires {st[1]}." if st else "")
        repairs.append({"source": u, "target": v, "classes": [cls[u], cls[v]],
                        "keywords_from": d.get("keywords"), "keywords_to": relabel_keywords(d.get("keywords")),
                        "direction": list(st) if st else None, "description": new_desc})
    return repairs


async def apply_repairs(kb: Path, repairs: list):
    from ask_kb import open_kb

    rag = await open_kb(kb)
    for r in repairs:
        await rag.lightrag.aedit_relation(r["source"], r["target"],
                                          {"keywords": r["keywords_to"], "description": r["description"]})
    await rag.finalize_storages()


def main(argv=None):
    p = argparse.ArgumentParser(description="Relabel 'uses' edges that violate the ontology schema as 'requires'")
    p.add_argument("kb", nargs="?", type=Path, default=STORAGE_DIR / "ontology_norm_text")
    p.add_argument("--out", type=Path, default=None, help="output KB folder (default: <name>_schema_text)")
    p.add_argument("--run", action="store_true", help="apply the repairs (without it: dry run)")
    p.add_argument("--force", action="store_true", help="overwrite the output folder if it exists")
    args = p.parse_args(argv)
    out = args.out or default_output(args.kb)

    G = nx.read_graphml(args.kb / "graph_chunk_entity_relation.graphml")
    repairs = plan_repairs(G)
    with_dir = sum(r["direction"] is not None for r in repairs)
    pairs = {}
    for r in repairs:
        key = " – ".join(sorted(r["classes"]))
        pairs[key] = pairs.get(key, 0) + 1
    print(f"'uses' edges that violate the schema: {len(repairs)} (direction stated: {with_dir})")
    for k, n in sorted(pairs.items(), key=lambda x: -x[1]):
        print(f"  {k}: {n}")
    for r in repairs[:15]:
        arrow = f"{r['direction'][0]} -> {r['direction'][1]}" if r["direction"] else f"{r['source']} ? {r['target']}"
        print(f"  {arrow}")

    if not args.run:
        print(f"\nDry run, nothing changed. Add --run to write the repaired KB to {out}")
        return repairs

    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} already exists; use --force to overwrite")
        shutil.rmtree(out)
    shutil.copytree(args.kb, out)
    print(f"\nCopied {args.kb.name} -> {out.name}; applying...")
    asyncio.run(apply_repairs(out, repairs))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = RESULTS_DIR / f"type_repair_{out.name}.json"
    report.write_text(json.dumps({"source": args.kb.name, "output": out.name, "repaired": len(repairs),
                                  "direction_stated": with_dir, "by_classes": pairs,
                                  "repairs": [{k: r[k] for k in ("source", "target", "classes", "direction")}
                                              for r in repairs]}, indent=2), encoding="utf-8")
    print(f"✅ Repaired KB: {out}\nReport: {report}\nNext: python src/eval_relations.py {out}")
    return repairs


if __name__ == "__main__":
    main()
