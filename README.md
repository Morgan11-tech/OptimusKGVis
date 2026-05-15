# OptimusKG Disease Visualizer

Interactive browser-based knowledge graph visualizations built on OptimusKG.
Two tools are included: one for exploring a single disease, one for comparing two diseases side by side.

---

## Installation

```bash
pip install optimuskg polars
```

No other dependencies are required. The HTML templates load vis-network from a CDN, so an internet connection is needed when opening the output files for the first time.

---

## Files

```
disease_subgraph.py       Single disease explorer
compare_diseases.py       Two-disease bridge comparison
template.html             Template used by disease_subgraph.py
compare_template.html     Template used by compare_diseases.py
```

Keep all four files in the same directory.

---

## Running the single disease explorer

Edit the variables at the top of `disease_subgraph.py`, then run:

```bash
python disease_subgraph.py
```

Output: `{disease}_subgraph.html`

Open the file in any modern browser.

### Variables

| Variable | Default | What it controls |
|---|---|---|
| `DISEASE_QUERY` | `"alzheimer"` | Search term used to find the disease. Partial matches are supported. The shortest matching name is selected automatically. |
| `MAX_GENES` | `25` | Number of gene associations to load. The disease-gene edge file has 9.7 million rows, so keep this low during exploration. |
| `MAX_PHENOTYPES` | `20` | Number of phenotype associations to load. |

---

## Running the disease comparison

Edit the variables at the top of `compare_diseases.py`, then run:

```bash
python compare_diseases.py
```

Output: `{disease_a}_vs_{disease_b}.html`

Open the file in any modern browser.

### Variables

| Variable | Default | What it controls |
|---|---|---|
| `DISEASE_A_QUERY` | `"alzheimer"` | First disease. Same matching rules as above. |
| `DISEASE_B_QUERY` | `"parkinson"` | Second disease. |
| `MAX_GENES_SAMPLE` | `200` | Genes loaded per disease before computing overlap. A higher value finds more shared genes but takes longer. |
| `MAX_UNIQUE_GENES` | `15` | Unique genes shown per disease after the overlap is computed. Shared genes are always shown in full. |
| `MAX_PHENOTYPES` | `20` | Phenotypes loaded per disease before computing overlap. |
| `MAX_UNIQUE_DRUGS` | `30` | Unique drugs shown per disease. All shared drugs are always shown regardless of this limit. |

---

## Disease query examples

These queries are known to return well-connected results with drugs, genes, and phenotypes.

**Single disease**

```
alzheimer
parkinson
breast cancer
lung cancer
type 2 diabetes
multiple sclerosis
schizophrenia
epilepsy
```

**Comparisons worth exploring**

```
alzheimer       vs   parkinson           Shared neurodegeneration mechanisms
alzheimer       vs   type 2 diabetes     Insulin signalling overlap
breast cancer   vs   lung cancer         Shared oncology drugs
multiple sclerosis vs lupus              Shared autoimmune pathways
schizophrenia   vs   bipolar disorder    Psychiatric comorbidity
epilepsy        vs   schizophrenia       Shared gene associations
```

---

## Notes

The disease search selects the shortest matching name, which is almost always the primary disease entry rather than a subtype or biomarker measurement. If the wrong disease is selected, check the printed match table and make the query more specific. For example, use `"type 2 diabetes"` instead of `"diabetes"` to avoid matching type 1 and gestational variants.

Phenotype matching uses cross-references to handle ontology differences between MONDO and EFO identifiers. If phenotype count is zero, the printed output will show which identifier format the edge file uses, which helps diagnose the mismatch.
