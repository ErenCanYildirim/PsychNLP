# PsychNLP - Clinical Text to Knowledge Graph

A Streamlit application that processes clinical psychology text through a 7-step NLP pipeline and converts the extracted structure into an interactive RDF knowledge graph. Built as a university NLP project using ScispaCy and RDFLib.
 
---

## What It Does


Paste any clinical psychology text and the pipeline:
 
1. Normalizes and tokenises the input using ScispaCy's biomedical language model (`en_core_sci_md`)
2. Runs POS tagging, named entity recognition, dependency parsing, lemmatisation, and stopword removal
3. Maps extracted entities to typed RDF subjects (`Disorder`, `SymptomCategory`, `DiagnosticReference`, `ClinicalEntity`)
4. Extracts semantic relationships from dependency parse patterns (copula definitions, passive constructions, accompaniment relations)
5. Renders an interactive knowledge graph with Plotly, exportable as Turtle (`.ttl`) or JSON

**Example input:**
> *"Panic attacks are discrete episodes of intense fear or discomfort, accompanied by physical and cognitive symptoms, as listed in the DSM-5 panic attack checklist."*

**Output:** RDF triples expressing that panic attacks are `describedAs` discrete episodes, `hasSymptom` physical and cognitive symptoms, and `refersToDiagnostic` the DSM-5 checklist, visualised as an interactive graph.
 
---


## Project Structure
 
```
src/
├── app.py                        # Streamlit UI — entry point
├── nlp_pipeline/
│   ├── nlp_data_models.py        # Dataclasses: InputText, Token, Entity, PipelineResults
│   └── nlp_processor.py         # PipelineExecutor — 7-step sequential NLP pipeline
├── rdf_generator/
│   └── rdf_generator.py         # RDFGenerator — entity mapping + relationship extraction
└── graph_visualizer/
    └── graph_visualizer.py      # GraphVisualizer — NetworkX + Plotly rendering
 
tests/
├── test_nlp_data_models.py
├── test_nlp_processor.py
├── test_rdf_generator.py
└── test_graph_visualizer.py
 
environment.yml                   # Conda environment with all dependencies
setup.sh / setup.bat              # One-command environment setup
run.sh / run.bat                  # One-command app launch
```
 
---

## NLP Pipeline
 
**Entry point:** `src/nlp_pipeline/nlp_processor.py` — `PipelineExecutor`
 
| Step | Method | Description |
|---|---|---|
| 1 | `_normalize` | Collapses whitespace; preserves casing for ScispaCy compatibility |
| 2 | `_tokenize` | Extracts tokens with alpha/punct/digit flags |
| 3 | `_pos_tags` | Universal POS tags and Penn Treebank fine-grained tags |
| 4 | `_extract_entities` | ScispaCy biomedical NER with character offsets |
| 5 | `_parse_dependencies` | Full dependency tree with head/child relationships |
| 6 | `_lemmatize` | Lemmatisation with change tracking |
| 7 | `_remove_stopwords` | ScispaCy stopword list filtering |
 
Results are returned as a typed `PipelineResults` dataclass, including the raw spaCy `Doc` object for downstream processing.
 
---

## RDF Generation


**Entry point:** `src/rdf_generator/rdf_generator.py` — `RDFGenerator`
 
Three dependency parse patterns are used to extract semantic triples:
 
| Pattern | Example | Predicate |
|---|---|---|
| Noun copula (`X are Y`) | *Panic attacks are episodes* | `clinpsy:describedAs` |
| Adjective copula (`X are ADJ`) | *Attacks are accompanied by symptoms* | `clinpsy:characterizedBy` |
| Passive definition (`X is defined by Y`) | *Disorder is defined by criteria* | `clinpsy:definedBy` |
 
Relationship extraction targets verbs `accompany` and `list` to generate `hasSymptom` and `refersToDiagnostic` predicates. All triples are serialised in Turtle format and exportable directly from the UI.
 
Custom namespace: `http://example.org/clinical-psychology#`

---

## Knowledge Graph Visualisation

 
**Entry point:** `src/graph_visualizer/graph_visualizer.py` — `GraphVisualizer`
 
Converts the RDFLib graph to a NetworkX directed graph and renders it with Plotly. Supports three layout algorithms: `spring`, `circular`, and `kamada_kawai`. Nodes are colour-coded by entity type; edges are labelled with RDF predicates. Graph statistics (degree centrality, top connected entities, connectivity) are computed via NetworkX.


---
 
## Setup
 
### Prerequisites
 
- [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html)
### Install and Run
 
**macOS / Linux:**
```bash
chmod +x setup.sh run.sh
./setup.sh      # creates conda environment, installs ScispaCy model
./run.sh        # launches the Streamlit app
```
 
**Windows:**
```bat
setup.bat
run.bat
```
 
The setup scripts handle a known `srsly` package compatibility issue automatically.
 
The app will be available at `http://localhost:8501`.
 
---
 
## Running Tests
 
```bash
conda activate psych_nlp
pytest tests/ -v
```
 
Tests cover input validation, pipeline output structure, RDF triple generation, and graph statistics. The processor tests use a module-scoped fixture to avoid reloading the ScispaCy model on every test.
 
---


 
## Tech Stack
 
| Library | Purpose |
|---|---|
| ScispaCy (`en_core_sci_md`) | Biomedical NLP model |
| RDFLib | RDF triple generation and Turtle serialisation |
| NetworkX | Graph structure and centrality analysis |
| Plotly | Interactive graph visualisation |
| Streamlit | Web UI |
| pytest | Test suite |
 
---
 
*University NLP project. Python 3.11, Conda environment.*
