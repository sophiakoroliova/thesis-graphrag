# Ontology-Guided Knowledge Graph Construction for a University Course

Master's thesis: a method for automatically populating the knowledge graph of a linear algebra course from a PDF textbook using a domain ontology, compared against a baseline (RAG-Anything without an ontology).

- Domain ontology: [la_ontology](https://github.com/sophiakoroliova/la_ontology)
- Corpus: Lay, Lay, McDonald, *Linear Algebra and Its Applications*, 5th ed., chapters 1–5 without applied sections (238 pages)

## Pipeline

```mermaid
flowchart LR
    A["data/raw/Lay.pdf"] -->|"src/cut_pdf.py"| B["5 chapter PDFs"]
    B -->|"Google Drive"| C["colab/parse_mineru.ipynb<br/>MinerU 3.4.5, hybrid, GPU"]
    C -->|"Google Drive"| D["data/parsed/hybrid_full<br/>content_list.json"]
    D -->|"src/preprocess.py<br/>layout filter, equations → LaTeX"| E["src/build_kb.py<br/>RAG-Anything + LightRAG<br/>Gemini 3.5 Flash-Lite"]
    E --> F[("rag_storage/&lt;name&gt;<br/>graph + vectors")]
    F -->|"src/inspect_kb.py"| G["results/graph_metrics_*.json"]
    F -->|"src/ask_kb.py"| H["RAG answers"]
    O["ontology/<br/>la_ontology"] -.->|"--ontology:<br/>classes, relation types,<br/>naming vocabulary"| E
```

Parsing is the only step that runs in Colab (it needs a GPU); everything else runs locally. The parsed corpus is produced once and reused by both configurations (baseline and ontology-guided).

## Repository layout

```
src/
  config.py         all settings: paths, corpus pages, models, rate limits, LightRAG parameters
  cut_pdf.py        cuts the corpus and chapter PDFs out of the full textbook
  preprocess.py     prepares MinerU output (layout filter, text-only mode)
  gemini_funcs.py   LLM / vision / embeddings via the Gemini API: rate limits, retries, token accounting
  build_kb.py       builds a knowledge base
  inspect_kb.py     structural graph metrics -> results/
  ask_kb.py         queries a knowledge base
  compare_kb.py     side-by-side table of graph metrics
  normalize_kb.py   post-processing: merge synonyms into canonical ontology names, fix types
  repair_types.py   schema repair: 'uses' edges that violate the domain/range of uses -> 'requires'
  kg_export.py      the graph as typed, directed facts (shared by the two checks below)
  validate_shacl.py SHACL validation of a built graph against ontology/la-shapes.ttl (pySHACL)
  export_neo4j.py   load a built graph into Neo4j and run Cypher quality checks
  eval_relations.py relations vs. the ontology's own relations (gold standard), manual review sample
  eval_answers.py   answer quality (claim-based metrics, LLM judge), latency, Wilcoxon test
  ontology.py       reads the domain ontology (classes, relation types, vocabulary)
  ontology_prompt.py  ontology-guided extraction: prompt section, entity types, domain example
  check_setup.py    checks the API key, models and data
ontology/           domain ontology files (from la_ontology), see ontology/README.md
colab/
  parse_mineru.ipynb  PDF parsing in Colab
tests/
  test_preprocess.py  offline tests (no API calls)
  test_ontology.py    offline tests of the ontology-guided method, incl. a gold-leakage check
  test_normalize.py   offline tests of the normalisation plan
  test_eval_relations.py  offline tests of relation evaluation and the review CSV
  test_eval_answers.py    offline tests of answer evaluation: question set, metrics, Wilcoxon test
  test_repair_types.py    offline tests of the schema repair of relation types
  test_graph_checks.py    offline tests of the RDF export, SHACL validation and Neo4j load rows
eval/
  questions.json      70 questions with reference answers and textbook pages
  questions_review.csv  check of every reference answer against the textbook
  test_smoke.py       end-to-end run on chapter 3 (pytest --smoke, about $0.15)
run_all.py          the whole local pipeline in one command
data/               input data (not committed, see data/README.md)
results/            experiment metrics
```

## Reproducing the results

**Requirements:** Python 3.12 (MinerU 3.x does not support 3.14), a Gemini API key with billing enabled (Tier 1; free-tier limits are not enough), a Google account for Colab.

**1. Environment**

```powershell
git clone https://github.com/sophiakoroliova/thesis-graphrag.git
cd thesis-graphrag
py -3.12 -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
copy .env.example .env        # add your GEMINI_API_KEY
python src/check_setup.py
pytest                        # offline tests
```

**2. Corpus.** Put the textbook at `data/raw/Lay.pdf` and run `python src/cut_pdf.py`. This creates `data/pdf/chapters/lay_ch1.pdf … lay_ch5.pdf`.

**3. Parsing (Colab).** Upload the chapter PDFs to Google Drive under `Thesis_GraphRAG/pdf/chapters/`. Open `colab/parse_mineru.ipynb` in Colab, select a T4 GPU and click **Run all**. Then download `Thesis_GraphRAG/parsed/hybrid_full` from Drive into `data/parsed/hybrid_full`.

**4. Build the knowledge base and compute metrics**

```powershell
python run_all.py --text-only              # baseline, all chapters
python run_all.py --text-only --ask        # + sample questions
pytest --smoke                             # end-to-end pipeline check
```

## Baseline vs. proposed method

Both configurations share the same parsed corpus, chunking, models, LightRAG version (1.4.16) and retrieval settings. Only the extraction step differs:

| | Baseline | Ontology-guided (`--ontology`) |
|---|---|---|
| Entity types | LightRAG defaults (Person, Location, Event, Concept, Data, ...) | ontology classes: Concept, Theorem, Method, Example |
| Relation types | free-text keywords | first keyword is one of `requires`, `uses`, `broader`, `example_of`, `related_to` |
| Naming | free | canonical names from the ontology (with synonyms); no variable symbols or "Theorem 8"-style references |
| Prompt examples | LightRAG defaults (fiction, stock market) | one linear algebra example from outside the corpus (orthogonality, ch. 6) |
| Post-processing | none | `normalize_kb.py`: synonyms merged into the canonical name (e.g. Bases → Basis), ontology class enforced, leftover "Theorem N" references removed |

The ontology's own relations between elements are **not** given to the extractor: they serve as the gold standard for evaluating extracted prerequisites (`tests/test_ontology.py` checks that none of them leak into the prompt). The exact extraction prompt is saved next to each ontology-guided knowledge base (`extraction_system_prompt.txt`).

```powershell
python run_all.py --text-only --ontology       # proposed method, all chapters
python src/normalize_kb.py --run               # + normalisation -> rag_storage/ontology_norm_text
python src/repair_types.py --run               # + schema repair of relation types -> rag_storage/ontology_norm_schema_text
python src/inspect_kb.py rag_storage/ontology_norm_text
python src/compare_kb.py baseline_text ontology_text ontology_norm_text
```

**Relations vs. the gold standard.** All scripts in `src/` take the knowledge base folder as a positional argument:

```powershell
python src/eval_relations.py rag_storage/baseline_text
python src/eval_relations.py rag_storage/ontology_text
python src/eval_relations.py rag_storage/ontology_norm_text
python src/eval_relations.py rag_storage/ontology_norm_schema_text
```

Manual review of predicted prerequisites that are absent from the gold standard (already done; the labelled sample is `results/review_requires_ontology_norm_text.csv`):

```powershell
python src/eval_relations.py rag_storage/ontology_norm_text --review 50     # new random sample (seed 42)
# fill the verdict column with 1 / 0, then:
python src/eval_relations.py rag_storage/ontology_norm_text --score-review results/review_requires_ontology_norm_text.csv
```

An existing review CSV is never overwritten without `--force`, and it is scored automatically whenever the evaluation is re-run. The sample was pre-labelled by an LLM; all 50 verdicts were then checked by the author.

## Answer quality and latency

70 questions (`eval/questions.json`): 15 definitions, 15 relations, 30 prerequisites (P11–P30 added in a second round to give the prerequisite type enough questions for a paired test), 10 cross-chapter questions, each with a reference answer and the textbook pages it is based on. Both knowledge bases (`baseline_text`, `ontology_norm_text`) answer every question with the LLM cache switched off.

| Metric | Definition |
|---|---|
| Factual correctness (P / R / F1) | answer and reference are split into atomic claims; precision = answer claims supported by the reference, recall = reference claims supported by the answer (RAGAS definition). References are short, so precision also drops when an answer adds correct details |
| Contradiction rate | answer claims contradicted by the reference (errors, as opposed to extra details) |
| Faithfulness | answer claims supported by the retrieved context |
| Judge score | 1–5 against the reference; the judge does not know which knowledge base answered |
| Latency | each question asked 3 times; median per question, then median and p90; runs with API retries excluded |

The judge is `gemini-3.8-flash`, a stronger model than the one that answers. Differences are tested with the two-sided Wilcoxon signed-rank test on paired per-question scores (exact p for n ≤ 25), effect size r = Z/√n. 20 answers are scored blind by the author to validate the judge.

```powershell
python src/eval_answers.py answer --limit 5     # pilot: 5 questions, shows the real cost per query
python src/eval_answers.py judge --limit 5
python src/eval_answers.py answer               # all questions; finished ones are skipped
python src/eval_answers.py judge
python src/eval_answers.py report               # -> results/answers_report.json
python src/eval_answers.py review --n 20        # blind CSV for the manual check of the judge
python src/eval_answers.py review --score results/judge_review.csv
```

**Ablation: graph only.** In hybrid retrieval the answer also receives 11–12 text chunks of the textbook, which are identical for both knowledge bases. To measure the contribution of the graph itself, the questions are answered once more with the text chunks removed from the context (entities and relations keep the same token budgets):

```powershell
python src/eval_answers.py answer --graph-only --runs 1
python src/eval_answers.py judge --graph-only --no-faithfulness
python src/eval_answers.py report --graph-only      # -> results/answers_report_graphonly.json
```

Raw answers with the retrieved context go to `eval/runs/` (not committed: the context contains textbook text).

## Pinned settings

| Component | Value |
|---|---|
| Parsing | MinerU 3.4.5, backend `hybrid-auto-engine`, language `en` |
| Knowledge graph | RAG-Anything + LightRAG 1.4.16 |
| LLM | `gemini-3.5-flash-lite`, temperature 0, default thinking (0 tokens) |
| Embeddings | `gemini-embedding-001`, dimension 768 |
| Insertion mode | `--text-only`: equations as LaTeX in the text, figures as captions, tables as text |
| Retrieval | `hybrid`, no reranking |

The `--text-only` mode was chosen for cost reasons: full multimodal processing of 1,234 equations and 160 figures requires several thousand extra LLM calls per knowledge base. Both configurations receive identical input. The full mode is available by omitting `--text-only`.

**On reproducibility.** Even at temperature 0, Gemini responses may vary slightly between runs, so the same code, versions and settings produce similar rather than bit-identical results. To reproduce the exact knowledge bases reported here, the LightRAG response cache (`rag_storage/*/kv_store_llm_response_cache.json`) is archived separately together with the experiment results.

## Current results

| Configuration | Entities | Relations | Entity types | Isolated | Build time | Cost |
|---|---|---|---|---|---|---|
| baseline (`--text-only`) | 1,142 | 1,635 | 13 | 154 (13%) | ~5 min | ~$1.50 |
| ontology-guided (`--text-only --ontology`) | 421 | 1,054 | 4 | 15 (3.6%) | ~5 min | ~$1.62 |
| + normalisation | 406 | 1,016 | 4 | 14 (3.4%) | < 1 min | < $0.01 |

### Graph quality

| Metric | Baseline | Ontology-guided | + normalisation |
|---|---|---|---|
| Ontology elements covered (of 111) | 76.6% | 100% | 100% |
| Notation entities (Matrix A, T, ...) | 163 | 0 | 0 |
| Numbered references (Theorem 8, ...) | 131 | 8 | 0 |
| Duplicate nodes of an ontology element | 26 | 7 | 0 |
| Largest hub (degree) | 229 (Matrix A) | 66 (Matrix) | 64 (Matrix) |
| Relations with an ontology type | 0% | 100% | 100% |

### Relations vs. the ontology's own relations (gold standard, never shown to the extractor)

| Metric | Baseline | Ontology-guided + normalisation |
|---|---|---|
| Gold prerequisite pairs linked by any edge (of 160) | 16% | 86% |
| Gold relations found with any of requires/uses/broader | — | 82% |
| Prerequisites (`requires`): strict precision / estimated precision* | — | 28% / 64% |
| Prerequisites (`requires`): directed recall | — | 34% |

\* 50 randomly sampled predicted prerequisites absent from the gold standard were labelled manually (`results/review_requires_ontology_norm_text.csv`); 50% were judged correct.

### Graph checks: SHACL and Neo4j

The graph of a knowledge base is exported to RDF and validated with pySHACL against the shapes of `ontology/la-shapes.ttl` that apply to a built graph (S3: domain/range of `requires` and `uses`, S5: no prerequisite cycles, S6: `requires` duplicating `broader`). Only edges whose direction is stated in their description are exported. No API calls.

```
python src/validate_shacl.py rag_storage/ontology_text
python src/validate_shacl.py rag_storage/ontology_norm_text
python src/validate_shacl.py rag_storage/ontology_norm_schema_text      # -> results/shacl_<kb>.json
```

The same graphs can be loaded into Neo4j (e.g. Neo4j Desktop, a local DBMS) for exploration in Neo4j Browser and for the same checks in Cypher. Set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` in `.env`, then:

```
python src/export_neo4j.py rag_storage/baseline_text
python src/export_neo4j.py rag_storage/ontology_norm_text
python src/export_neo4j.py rag_storage/ontology_norm_schema_text        # -> results/neo4j_checks_<kb>.json
python src/export_neo4j.py --cypher                                     # the check queries, for Neo4j Browser
```

