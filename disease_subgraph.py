"""
disease_subgraph.py
-------------------
Loads a disease subgraph from OptimusKG and renders it into
template.html, producing a self-contained interactive HTML file.

Usage
-----
    python disease_subgraph.py

Output
------
    {disease}_subgraph.html   -- open in any modern browser

Dependencies
------------
    pip install optimuskg polars

The HTML template (template.html) must sit in the same directory.
It uses vis-network from a CDN, so an internet connection is needed
the first time a researcher opens the file.
"""

import json
import os
from collections import Counter

import optimuskg
import polars as pl


# ── Configuration ──────────────────────────────────────────────────────
#
# Change DISEASE_QUERY to explore a different disease.
# Increase MAX_GENES / MAX_PHENOTYPES carefully — large counts slow
# the browser's physics layout and reduce readability.

DISEASE_QUERY  = "lung cancer"
MAX_GENES      = 200
MAX_PHENOTYPES = 20


# ── Safe loaders ───────────────────────────────────────────────────────
#
# OptimusKG file naming is not fully documented for every edge type.
# Each loader tries the most likely name first, then a common fallback.
# The print statements make it easy to see which name resolved.

def safe_load(primary, fallback=None):
    """Load a parquet file, falling back to an alternative name if needed."""
    try:
        df = optimuskg.load_parquet(primary)
        print(f"  loaded {primary}  ({len(df)} rows)")
        return df
    except Exception as err:
        print(f"  could not load {primary}: {err}")
        if fallback:
            print(f"  trying fallback: {fallback}")
            df = optimuskg.load_parquet(fallback)
            print(f"  loaded {fallback}  ({len(df)} rows)")
            return df
        return pl.DataFrame()


def safe_get_file(primary, fallback=None):
    """Download a parquet file locally for lazy scanning, with fallback."""
    try:
        path = optimuskg.get_file(primary)
        print(f"  cached {primary}")
        return path
    except Exception as err:
        print(f"  could not get {primary}: {err}")
        if fallback:
            path = optimuskg.get_file(fallback)
            print(f"  cached {fallback}")
            return path
        return None


# ── Step 1: Find the disease ───────────────────────────────────────────
#
# Sorting by name length (ascending) ensures the shortest, most general
# match wins. "Alzheimer disease" beats "Alzheimer's disease biomarker
# measurement" because it is the parent concept with the broadest
# drug and gene associations.

print(f"\nSearching for '{DISEASE_QUERY}'...")
diseases = optimuskg.load_parquet("nodes/disease.parquet")

matches = (
    diseases
    .filter(
        pl.col("properties").struct.field("name")
        .str.to_lowercase()
        .str.contains(DISEASE_QUERY)
    )
    .select([
        "id",
        pl.col("properties").struct.field("name").alias("name"),
        pl.col("properties").struct.field("description").alias("description"),
    ])
    .with_columns(pl.col("name").str.len_chars().alias("name_len"))
    .sort("name_len")
    .drop("name_len")
)

print(matches.select(["id", "name"]))

disease_id   = matches[0, "id"]
disease_name = matches[0, "name"]
disease_desc = matches[0, "description"] or ""
print(f"\nUsing: {disease_name} ({disease_id})")

# Collect all matched variant IDs (MONDO, EFO, Orphanet, etc.).
# Phenotype and anatomy edges are often stored under EFO IDs even when
# the primary disease has a MONDO ID, so we need the full set.
all_disease_ids = matches["id"].to_list()

# Also extract cross-references from the primary node's properties.
# These link e.g. MONDO:0004975 to EFO:0000695, OMIM:104300, etc.
xrefs = []
try:
    props = diseases.filter(pl.col("id") == disease_id)[0, "properties"]
    for field in ["xrefs", "database_cross_references", "synonym_ids", "equivalent_ids"]:
        val = props.get(field) if hasattr(props, "get") else None
        if val and isinstance(val, list):
            xrefs = [str(x) for x in val]
            print(f"  Found {len(xrefs)} cross-references via '{field}' field")
            break
except Exception as err:
    print(f"  Cross-reference extraction skipped: {err}")

# The unified lookup set used when filtering edges that may use
# a different ontology namespace than the primary disease ID.
all_lookup_ids = list(set([disease_id] + all_disease_ids + xrefs))
print(f"  Using {len(all_lookup_ids)} equivalent IDs for broad edge lookup")


# ── Step 2: Load edges ─────────────────────────────────────────────────

print("\nLoading edges...")

# Drug -> Disease  (relation types: INDICATION, CONTRAINDICATION, OFF_LABEL_USE)
# This file is ~70K rows, small enough to load fully and filter in memory.
drg_dis_all = safe_load(
    "edges/drug_disease.parquet",
    fallback="edges/drg_dis.parquet",
)
drg_dis_edges = (
    drg_dis_all.filter(pl.col("to") == disease_id)
    if len(drg_dis_all) > 0 else drg_dis_all
)
print(f"  Drug-Disease matched: {len(drg_dis_edges)}")

# Disease -> Gene  (relation type: ASSOCIATED_WITH)
# This file is ~9.7M rows. Use lazy scanning so only the matching rows
# are read into memory. The limit caps gene count for readability.
dis_gen_path  = safe_get_file(
    "edges/disease_gene.parquet",
    fallback="edges/dis_gen.parquet",
)
dis_gen_edges = pl.DataFrame()
if dis_gen_path:
    dis_gen_edges = (
        pl.scan_parquet(dis_gen_path)
        .filter(pl.col("from").is_in(all_lookup_ids))
        .limit(MAX_GENES)
        .collect()
    )
    print(f"  Disease-Gene matched (capped {MAX_GENES}): {len(dis_gen_edges)}")

# Disease -> Phenotype  (relation type: PHENOTYPE_PRESENT)
# Uses all_lookup_ids because phenotype edges are indexed by EFO IDs
# even when the primary disease entry uses a MONDO ID.
dis_phe_all = safe_load(
    "edges/disease_phenotype.parquet",
    fallback="edges/dis_phe.parquet",
)
dis_phe_edges = pl.DataFrame()
if len(dis_phe_all) > 0:
    dis_phe_edges = (
        dis_phe_all
        .filter(pl.col("from").is_in(all_lookup_ids))
        .head(MAX_PHENOTYPES)
    )
    if len(dis_phe_edges) == 0:
        # Diagnostic: show what ID format the edge file actually uses
        sample = dis_phe_all["from"].unique().head(5).to_list()
        print(f"  Disease-Phenotype: 0 matches")
        print(f"    Edge file uses IDs like: {sample}")
        print(f"    Our lookup IDs include:  {all_lookup_ids[:5]}")
    else:
        sources = dis_phe_edges["from"].unique().to_list()
        print(f"  Disease-Phenotype matched: {len(dis_phe_edges)} (via {sources})")


# ── Step 3: Resolve node names ─────────────────────────────────────────

print("\nResolving node names...")


def resolve_nodes(parquet_file, ids, fields: dict):
    """
    Fetch a subset of nodes by ID and extract specific property fields.

    Parameters
    ----------
    parquet_file : str
        Path within the OptimusKG file system (e.g. "nodes/drug.parquet").
    ids : list
        Node IDs to retrieve.
    fields : dict
        Mapping of { output_column_name: struct_field_name }.
        All fields are read from the nested 'properties' struct column.
    """
    if not ids:
        return pl.DataFrame()

    local_path   = optimuskg.get_file(parquet_file)
    select_exprs = ["id"] + [
        pl.col("properties").struct.field(src).alias(dst)
        for dst, src in fields.items()
    ]
    return (
        pl.scan_parquet(local_path)
        .filter(pl.col("id").is_in(ids))
        .collect()
        .select(select_exprs)
    )


drug_nodes = resolve_nodes(
    "nodes/drug.parquet",
    drg_dis_edges["from"].to_list() if len(drg_dis_edges) > 0 else [],
    {"name": "name", "drug_type": "type", "is_approved": "is_approved"},
)

gene_nodes = resolve_nodes(
    "nodes/gene.parquet",
    dis_gen_edges["to"].to_list() if len(dis_gen_edges) > 0 else [],
    {"symbol": "symbol", "full_name": "name", "biotype": "biotype"},
)

phe_nodes = resolve_nodes(
    "nodes/phenotype.parquet",
    dis_phe_edges["to"].to_list() if len(dis_phe_edges) > 0 else [],
    {"name": "name"},
)

print(f"  Drugs: {len(drug_nodes)}  |  Genes: {len(gene_nodes)}  |  Phenotypes: {len(phe_nodes)}")


# ── Step 4: Build the graph data structure ─────────────────────────────
#
# The template expects:
#   {
#     meta:  { title, disease_id, description, counts, edge_counts },
#     nodes: [ { id, label, type, size, props: {...} }, ... ],
#     edges: [ { id, from, to, relation }, ... ],
#   }
#
# `props` carries any extra fields shown in the details panel.
# Add or remove props fields here to control what researchers see.

print("\nBuilding graph data...")

nodes = []
edges = []
seen  = set()   # guard against duplicate nodes when multiple edges share a source


def push_node(node_id, label, node_type, size, **props):
    """Add a node only if it has not been added before."""
    if node_id in seen:
        return
    seen.add(node_id)
    nodes.append({
        "id":    node_id,
        "label": label,
        "type":  node_type,
        "size":  size,
        "props": {k: v for k, v in props.items() if v is not None},
    })


# Disease node (the central anchor)
push_node(
    disease_id,
    disease_name,
    "DIS",
    36,
    description=disease_desc,
    xrefs=(", ".join(xrefs[:10]) if xrefs else None),
)

# Drug nodes and their edges to the disease
drug_lookup = {r["id"]: r for r in drug_nodes.iter_rows(named=True)}
for row in drg_dis_edges.iter_rows(named=True):
    did = row["from"]
    if did not in drug_lookup:
        continue
    d = drug_lookup[did]
    # Truncate long drug names in the graph label; full name is in props
    label = d["name"] if len(d["name"]) <= 22 else d["name"][:21] + "."
    push_node(
        did, label, "DRG", 16,
        full_name=d["name"],
        drug_type=d.get("drug_type"),
        approved=("Yes" if d.get("is_approved") else "No"),
    )
    edges.append({
        "id":       len(edges),
        "from":     did,
        "to":       disease_id,
        "relation": row["relation"],
    })

# Gene nodes and their edges from the disease
gene_lookup = {r["id"]: r for r in gene_nodes.iter_rows(named=True)}
for row in dis_gen_edges.iter_rows(named=True):
    gid = row["to"]
    if gid not in gene_lookup:
        continue
    g   = gene_lookup[gid]
    sym = g["symbol"] or gid
    push_node(
        gid, sym, "GEN", 14,
        full_name=g.get("full_name"),
        biotype=g.get("biotype"),
    )
    edges.append({
        "id":       len(edges),
        "from":     disease_id,
        "to":       gid,
        "relation": row["relation"],
    })

# Phenotype nodes and their edges from the disease
phe_lookup = {r["id"]: r for r in phe_nodes.iter_rows(named=True)}
for row in dis_phe_edges.iter_rows(named=True):
    pid = row["to"]
    if pid not in phe_lookup:
        continue
    p = phe_lookup[pid]
    push_node(pid, p["name"], "PHE", 13)
    edges.append({
        "id":       len(edges),
        "from":     disease_id,
        "to":       pid,
        "relation": row["relation"],
    })

# Summary counts for the sidebar and header
type_counts     = dict(Counter(n["type"]       for n in nodes))
relation_counts = dict(Counter(e["relation"]   for e in edges))

graph_data = {
    "meta": {
        "title":       disease_name,
        "disease_id":  disease_id,
        "description": disease_desc,
        "counts":      type_counts,
        "edge_counts": relation_counts,
    },
    "nodes": nodes,
    "edges": edges,
}

print(f"  Nodes: {len(nodes)}  |  Edges: {len(edges)}")
print(f"  Node types:      {type_counts}")
print(f"  Relation types:  {relation_counts}")


# ── Step 5: Render the template ────────────────────────────────────────
#
# The template expects exactly one placeholder: __GRAPH_DATA__
# It is replaced with the serialised JSON of graph_data.
# default=str handles any non-serialisable values (e.g. Polars structs).

template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")

with open(template_path, "r", encoding="utf-8") as f:
    template = f.read()

html = template.replace(
    "__GRAPH_DATA__",
    json.dumps(graph_data, ensure_ascii=False, default=str),
)

output = DISEASE_QUERY.replace(" ", "_") + "_subgraph.html"
with open(output, "w", encoding="utf-8") as f:
    f.write(html)

print(f"\nSaved -> {output}")
print(f"Open:    open {output}")