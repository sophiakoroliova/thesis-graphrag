# kg_export.py — a LightRAG graph as typed, directed facts: the common input of the SHACL
# validation (validate_shacl.py) and of the Neo4j export (export_neo4j.py).
#
# LightRAG stores an undirected graph whose edges carry free-text keywords and descriptions.
# For both targets every edge is turned into
#   * a relation type: the first ontology relation type found among its keywords
#     (requires, uses, broader, example_of, related_to) or "related" if it has none;
#   * a direction: recovered from the description with the same patterns as in
#     eval_relations.py; if the description does not state it, the edge is kept as undirected.
# Nodes keep their name, entity type, description and — if the name is an ontology label —
# the IRI and class of the ontology element.
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from eval_relations import direction
from inspect_kb import RELATION_TYPES
from ontology import load_ontology

KNOWLEDGE_CLASSES = {"concept": "Concept", "theorem": "Theorem", "method": "Method", "example": "Example"}


@dataclass
class Node:
    name: str
    entity_type: str                 # as stored by LightRAG (lower case)
    cls: str | None                  # Concept / Theorem / Method / Example, or None for other types
    iri: str | None = None           # ontology element, if the name is one of its labels
    description: str = ""


@dataclass
class Fact:
    source: str
    target: str
    rel: str                         # requires / uses / broader / example_of / related_to / related
    directed: bool                   # False: the description does not say which way the edge goes
    keywords: str = ""
    description: str = ""
    types: list = field(default_factory=list)   # all relation types found among the keywords


def edge_type_list(data: dict) -> list:
    kws = {k.strip().lower().replace(" ", "_") for k in (data.get("keywords") or "").split(",") if k.strip()}
    return [t for t in RELATION_TYPES if t in kws]


def load_graph(kb: Path) -> nx.Graph:
    return nx.read_graphml(Path(kb) / "graph_chunk_entity_relation.graphml")


def extract(G: nx.Graph, onto=None):
    """(nodes, facts) of a LightRAG graph. Pure function: no storage access, no API calls."""
    onto = onto or load_ontology()
    index = onto.label_index()
    nodes = {}
    for n, d in G.nodes(data=True):
        el = index.get(n.strip().lower())
        etype = (d.get("entity_type") or "").strip().lower()
        cls = el.cls if el is not None else KNOWLEDGE_CLASSES.get(etype)
        nodes[n] = Node(n, etype, cls, el.iri if el is not None else None, d.get("description") or "")

    def aliases(name):
        el = index.get(name.strip().lower())
        return el.all_labels if el is not None else ()

    facts = []
    for u, v, d in G.edges(data=True):
        types = edge_type_list(d)
        rel = types[0] if types else "related"
        st = direction(u, v, rel, d.get("description"), aliases(u), aliases(v)) if types else None
        src, tgt = st if st else (u, v)
        facts.append(Fact(src, tgt, rel, st is not None, d.get("keywords") or "", d.get("description") or "", types))
    return nodes, facts
