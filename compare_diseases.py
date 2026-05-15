"""
compare_diseases.py
-------------------
Compares two diseases by loading their drug, gene, and phenotype
connections from OptimusKG, then computing shared vs unique entities.

The output is a self-contained HTML file showing a bridge graph:
two pinned disease nodes with shared entities clustering between them
and unique entities orbiting each disease separately.

Usage
-----
    python compare_diseases.py

Output
------
    {disease_a}_vs_{disease_b}.html

Dependencies
------------
    pip install optimuskg polars

compare_template.html must be in the same directory.
"""

import json
import os
from collections import Counter

import optimuskg
import polars as pl


# ── Configuration ──────────────────────────────────────────────────────

DISEASE_A_QUERY = "alzheimer"
DISEASE_B_QUERY = "parkinson"

# Genes are loaded via lazy scan. We sample more than we show so that
# the overlap computation has enough data to find shared genes.
# Then we cap unique genes to keep the graph readable.
MAX_GENES_SAMPLE   = 200   # genes loaded per disease before overlap computation
MAX_UNIQUE_GENES   = 15    # unique genes shown per disease after overlap
MAX_PHENOTYPES     = 20    # phenotypes loaded per disease before overlap
MAX_UNIQUE_DRUGS   = 30    # unique drugs shown per disease (all shared drugs shown)


# ── Helpers ────────────────────────────────────────────────────────────

def safe_load(primary, fallback=None):
    try:
        df = optimuskg.load_parquet(primary)
        print(f"  loaded {primary}  ({len(df)} rows)")
        return df
    except Exception as err:
        print(f"  could not load {primary}: {err}")
        if fallback:
            df = optimuskg.load_parquet(fallback)
            print(f"  loaded {fallback}  ({len(df)} rows)")
            return df
        return pl.DataFrame()


def safe_get_file(primary, fallback=None):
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


def find_disease(query, diseases_df):
    """
    Find the primary disease matching a query string.
    Sorts by name length ascending so the most general entry wins
    over sub-types and biomarker measurements.
    Returns (id, name, description, all_matched_ids, xrefs).
    """
    matches = (
        diseases_df
        .filter(
            pl.col("properties").struct.field("name")
            .str.to_lowercase()
            .str.contains(query)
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

    if len(matches) == 0:
        raise ValueError(f"No disease found matching '{query}'")

    print(matches.select(["id", "name"]))

    disease_id   = matches[0, "id"]
    disease_name = matches[0, "name"]
    disease_desc = matches[0, "description"] or ""
    all_ids      = matches["id"].to_list()

    # Pull cross-references from the node properties to catch ontology mismatches
    xrefs = []
    try:
        props = diseases_df.filter(pl.col("id") == disease_id)[0, "properties"]
        for field in ["xrefs", "database_cross_references", "synonym_ids"]:
            val = props.get(field) if hasattr(props, "get") else None
            if val and isinstance(val, list):
                xrefs = [str(x) for x in val]
                print(f"  {len(xrefs)} cross-references via '{field}'")
                break
    except Exception:
        pass

    all_lookup_ids = list(set([disease_id] + all_ids + xrefs))
    print(f"  Using {len(all_lookup_ids)} equivalent IDs for edge lookup")
    return disease_id, disease_name, disease_desc, all_lookup_ids


def resolve_nodes(parquet_file, ids, fields: dict):
    """
    Fetch a subset of nodes by ID, extracting named property fields.
    fields: { output_column: struct_field_name }
    """
    if not ids:
        return pl.DataFrame()
    path = optimuskg.get_file(parquet_file)
    select_exprs = ["id"] + [
        pl.col("properties").struct.field(src).alias(dst)
        for dst, src in fields.items()
    ]
    return (
        pl.scan_parquet(path)
        .filter(pl.col("id").is_in(ids))
        .collect()
        .select(select_exprs)
    )


def build_summary(name_a, name_b, shared_counts):
    """
    Generate a plain-English sentence describing the shared connections.
    """
    parts = []
    labels = {"DRG": "drug", "GEN": "gene", "PHE": "phenotype"}
    for entity_type, label in labels.items():
        count = shared_counts.get(entity_type, 0)
        if count > 0:
            parts.append(f"{count} {label}{'s' if count != 1 else ''}")

    if not parts:
        return (
            f"{name_a} and {name_b} have no directly shared connections "
            f"in this dataset at the queried depth."
        )

    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = parts[0] + " and " + parts[1]
    else:
        joined = ", ".join(parts[:-1]) + ", and " + parts[-1]

    return f"{name_a} and {name_b} share {joined} in this dataset."


# ── Step 1: Load disease index once (shared by both queries) ───────────

print("\nLoading disease index...")
diseases = optimuskg.load_parquet("nodes/disease.parquet")


# ── Step 2: Find both diseases ─────────────────────────────────────────

print(f"\nDisease A: searching for '{DISEASE_A_QUERY}'...")
id_a, name_a, desc_a, lookup_a = find_disease(DISEASE_A_QUERY, diseases)
print(f"  Using: {name_a} ({id_a})")

print(f"\nDisease B: searching for '{DISEASE_B_QUERY}'...")
id_b, name_b, desc_b, lookup_b = find_disease(DISEASE_B_QUERY, diseases)
print(f"  Using: {name_b} ({id_b})")


# ── Step 3: Load edges for both diseases ───────────────────────────────

print("\nLoading drug-disease edges...")
drg_dis_all = safe_load("edges/drug_disease.parquet", fallback="edges/drg_dis.parquet")

edges_drg_a = (
    drg_dis_all.filter(pl.col("to") == id_a)
    if len(drg_dis_all) > 0 else drg_dis_all
)
edges_drg_b = (
    drg_dis_all.filter(pl.col("to") == id_b)
    if len(drg_dis_all) > 0 else drg_dis_all
)
print(f"  Disease A drug edges: {len(edges_drg_a)}")
print(f"  Disease B drug edges: {len(edges_drg_b)}")

print("\nLoading disease-gene edges...")
dis_gen_path = safe_get_file("edges/disease_gene.parquet", fallback="edges/dis_gen.parquet")

edges_gen_a = pl.DataFrame()
edges_gen_b = pl.DataFrame()
if dis_gen_path:
    edges_gen_a = (
        pl.scan_parquet(dis_gen_path)
        .filter(pl.col("from").is_in(lookup_a))
        .limit(MAX_GENES_SAMPLE)
        .collect()
    )
    edges_gen_b = (
        pl.scan_parquet(dis_gen_path)
        .filter(pl.col("from").is_in(lookup_b))
        .limit(MAX_GENES_SAMPLE)
        .collect()
    )
    print(f"  Disease A gene edges: {len(edges_gen_a)} (sampled {MAX_GENES_SAMPLE})")
    print(f"  Disease B gene edges: {len(edges_gen_b)} (sampled {MAX_GENES_SAMPLE})")

print("\nLoading disease-phenotype edges...")
dis_phe_all = safe_load("edges/disease_phenotype.parquet", fallback="edges/dis_phe.parquet")

edges_phe_a = pl.DataFrame()
edges_phe_b = pl.DataFrame()
if len(dis_phe_all) > 0:
    edges_phe_a = dis_phe_all.filter(pl.col("from").is_in(lookup_a)).head(MAX_PHENOTYPES)
    edges_phe_b = dis_phe_all.filter(pl.col("from").is_in(lookup_b)).head(MAX_PHENOTYPES)
    print(f"  Disease A phenotype edges: {len(edges_phe_a)}")
    print(f"  Disease B phenotype edges: {len(edges_phe_b)}")


# ── Step 4: Compute shared vs unique entity sets ───────────────────────

print("\nComputing overlaps...")

# Drug sets
drug_ids_a = set(edges_drg_a["from"].to_list()) if len(edges_drg_a) > 0 else set()
drug_ids_b = set(edges_drg_b["from"].to_list()) if len(edges_drg_b) > 0 else set()
shared_drug_ids   = drug_ids_a & drug_ids_b
unique_drug_ids_a = list(drug_ids_a - drug_ids_b)[:MAX_UNIQUE_DRUGS]
unique_drug_ids_b = list(drug_ids_b - drug_ids_a)[:MAX_UNIQUE_DRUGS]

# Gene sets
gene_ids_a = set(edges_gen_a["to"].to_list()) if len(edges_gen_a) > 0 else set()
gene_ids_b = set(edges_gen_b["to"].to_list()) if len(edges_gen_b) > 0 else set()
shared_gene_ids   = gene_ids_a & gene_ids_b
unique_gene_ids_a = list(gene_ids_a - gene_ids_b)[:MAX_UNIQUE_GENES]
unique_gene_ids_b = list(gene_ids_b - gene_ids_a)[:MAX_UNIQUE_GENES]

# Phenotype sets
phe_ids_a = set(edges_phe_a["to"].to_list()) if len(edges_phe_a) > 0 else set()
phe_ids_b = set(edges_phe_b["to"].to_list()) if len(edges_phe_b) > 0 else set()
shared_phe_ids   = phe_ids_a & phe_ids_b
unique_phe_ids_a = list(phe_ids_a - phe_ids_b)
unique_phe_ids_b = list(phe_ids_b - phe_ids_a)

shared_counts = {
    "DRG": len(shared_drug_ids),
    "GEN": len(shared_gene_ids),
    "PHE": len(shared_phe_ids),
}
print(f"  Shared drugs:      {shared_counts['DRG']}")
print(f"  Shared genes:      {shared_counts['GEN']}")
print(f"  Shared phenotypes: {shared_counts['PHE']}")


# ── Step 5: Resolve node names ─────────────────────────────────────────

print("\nResolving node names...")

all_drug_ids = list(shared_drug_ids | set(unique_drug_ids_a) | set(unique_drug_ids_b))
all_gene_ids = list(shared_gene_ids | set(unique_gene_ids_a) | set(unique_gene_ids_b))
all_phe_ids  = list(shared_phe_ids  | set(unique_phe_ids_a)  | set(unique_phe_ids_b))

drug_nodes = resolve_nodes(
    "nodes/drug.parquet", all_drug_ids,
    {"name": "name", "drug_type": "type", "is_approved": "is_approved"},
)
gene_nodes = resolve_nodes(
    "nodes/gene.parquet", all_gene_ids,
    {"symbol": "symbol", "full_name": "name", "biotype": "biotype"},
)
phe_nodes = resolve_nodes(
    "nodes/phenotype.parquet", all_phe_ids,
    {"name": "name"},
)

drug_lookup = {r["id"]: r for r in drug_nodes.iter_rows(named=True)}
gene_lookup = {r["id"]: r for r in gene_nodes.iter_rows(named=True)}
phe_lookup  = {r["id"]: r for r in phe_nodes.iter_rows(named=True)}

print(f"  Drugs: {len(drug_lookup)}  Genes: {len(gene_lookup)}  Phenotypes: {len(phe_lookup)}")


# ── Step 6: Build the graph data ───────────────────────────────────────
#
# Node status values:
#   "disease"  — the two anchor disease nodes (pinned)
#   "shared"   — connected to both diseases (bridge entities)
#   "unique_a" — connected to Disease A only
#   "unique_b" — connected to Disease B only
#
# Disease nodes are given fixed: True and explicit x, y positions
# so the physics places shared entities in the middle between them.

print("\nBuilding graph data...")

nodes  = []
edges  = []
seen   = set()

# --- Edge relation lookup by drug ID (used when building edges below) ---
# Maps drug_id -> its relation to Disease A
drg_rel_a = {}
if len(edges_drg_a) > 0:
    for row in edges_drg_a.iter_rows(named=True):
        drg_rel_a[row["from"]] = row["relation"]

drg_rel_b = {}
if len(edges_drg_b) > 0:
    for row in edges_drg_b.iter_rows(named=True):
        drg_rel_b[row["from"]] = row["relation"]

gen_rel_a = {}
if len(edges_gen_a) > 0:
    for row in edges_gen_a.iter_rows(named=True):
        gen_rel_a[row["to"]] = row["relation"]

gen_rel_b = {}
if len(edges_gen_b) > 0:
    for row in edges_gen_b.iter_rows(named=True):
        gen_rel_b[row["to"]] = row["relation"]

phe_rel_a = {}
if len(edges_phe_a) > 0:
    for row in edges_phe_a.iter_rows(named=True):
        phe_rel_a[row["to"]] = row["relation"]

phe_rel_b = {}
if len(edges_phe_b) > 0:
    for row in edges_phe_b.iter_rows(named=True):
        phe_rel_b[row["to"]] = row["relation"]


def push_node(node_id, label, node_type, status, size, **props):
    if node_id in seen:
        return
    seen.add(node_id)
    entry = {
        "id":     node_id,
        "label":  label,
        "type":   node_type,
        "status": status,
        "size":   size,
        "props":  {k: v for k, v in props.items() if v is not None},
    }
    nodes.append(entry)


def push_edge(from_id, to_id, relation):
    edges.append({
        "id":       len(edges),
        "from":     from_id,
        "to":       to_id,
        "relation": relation,
    })


# Disease nodes — pinned at opposite ends of the canvas
push_node(id_a, name_a, "DIS_A", "disease", 42,
          description=desc_a, fixed=True, x=-700, y=0)
push_node(id_b, name_b, "DIS_B", "disease", 42,
          description=desc_b, fixed=True, x=700,  y=0)

# --- Shared drugs (connected to both diseases) ---
for did in shared_drug_ids:
    if did not in drug_lookup:
        continue
    d = drug_lookup[did]
    label = d["name"] if len(d["name"]) <= 22 else d["name"][:21] + "."
    push_node(did, label, "DRG", "shared", 16,
              full_name=d["name"],
              drug_type=d.get("drug_type"),
              approved=("Yes" if d.get("is_approved") else "No"))
    push_edge(did, id_a, drg_rel_a.get(did, "ASSOCIATED_WITH"))
    push_edge(did, id_b, drg_rel_b.get(did, "ASSOCIATED_WITH"))

# --- Unique drugs for Disease A ---
for did in unique_drug_ids_a:
    if did not in drug_lookup:
        continue
    d = drug_lookup[did]
    label = d["name"] if len(d["name"]) <= 22 else d["name"][:21] + "."
    push_node(did, label, "DRG", "unique_a", 13,
              full_name=d["name"],
              drug_type=d.get("drug_type"),
              approved=("Yes" if d.get("is_approved") else "No"))
    push_edge(did, id_a, drg_rel_a.get(did, "ASSOCIATED_WITH"))

# --- Unique drugs for Disease B ---
for did in unique_drug_ids_b:
    if did not in drug_lookup:
        continue
    d = drug_lookup[did]
    label = d["name"] if len(d["name"]) <= 22 else d["name"][:21] + "."
    push_node(did, label, "DRG", "unique_b", 13,
              full_name=d["name"],
              drug_type=d.get("drug_type"),
              approved=("Yes" if d.get("is_approved") else "No"))
    push_edge(did, id_b, drg_rel_b.get(did, "ASSOCIATED_WITH"))

# --- Shared genes ---
for gid in shared_gene_ids:
    if gid not in gene_lookup:
        continue
    g   = gene_lookup[gid]
    sym = g["symbol"] or gid
    push_node(gid, sym, "GEN", "shared", 14,
              full_name=g.get("full_name"), biotype=g.get("biotype"))
    push_edge(id_a, gid, gen_rel_a.get(gid, "ASSOCIATED_WITH"))
    push_edge(id_b, gid, gen_rel_b.get(gid, "ASSOCIATED_WITH"))

# --- Unique genes for Disease A ---
for gid in unique_gene_ids_a:
    if gid not in gene_lookup:
        continue
    g   = gene_lookup[gid]
    sym = g["symbol"] or gid
    push_node(gid, sym, "GEN", "unique_a", 11,
              full_name=g.get("full_name"), biotype=g.get("biotype"))
    push_edge(id_a, gid, gen_rel_a.get(gid, "ASSOCIATED_WITH"))

# --- Unique genes for Disease B ---
for gid in unique_gene_ids_b:
    if gid not in gene_lookup:
        continue
    g   = gene_lookup[gid]
    sym = g["symbol"] or gid
    push_node(gid, sym, "GEN", "unique_b", 11,
              full_name=g.get("full_name"), biotype=g.get("biotype"))
    push_edge(id_b, gid, gen_rel_b.get(gid, "ASSOCIATED_WITH"))

# --- Shared phenotypes ---
for pid in shared_phe_ids:
    if pid not in phe_lookup:
        continue
    p = phe_lookup[pid]
    push_node(pid, p["name"], "PHE", "shared", 13)
    push_edge(id_a, pid, phe_rel_a.get(pid, "PHENOTYPE_PRESENT"))
    push_edge(id_b, pid, phe_rel_b.get(pid, "PHENOTYPE_PRESENT"))

# --- Unique phenotypes A ---
for pid in unique_phe_ids_a:
    if pid not in phe_lookup:
        continue
    p = phe_lookup[pid]
    push_node(pid, p["name"], "PHE", "unique_a", 11)
    push_edge(id_a, pid, phe_rel_a.get(pid, "PHENOTYPE_PRESENT"))

# --- Unique phenotypes B ---
for pid in unique_phe_ids_b:
    if pid not in phe_lookup:
        continue
    p = phe_lookup[pid]
    push_node(pid, p["name"], "PHE", "unique_b", 11)
    push_edge(id_b, pid, phe_rel_b.get(pid, "PHENOTYPE_PRESENT"))

# Counts for the sidebar
type_counts = dict(Counter(
    n["type"] for n in nodes if n["status"] != "disease"
))
relation_counts = dict(Counter(e["relation"] for e in edges))
status_counts = dict(Counter(n["status"] for n in nodes))

graph_data = {
    "meta": {
        "mode":    "compare",
        "title":   f"{name_a} vs {name_b}",
        "summary": build_summary(name_a, name_b, shared_counts),
        "disease_a": {
            "id":          id_a,
            "name":        name_a,
            "description": desc_a,
        },
        "disease_b": {
            "id":          id_b,
            "name":        name_b,
            "description": desc_b,
        },
        "shared_counts":   shared_counts,
        "unique_counts_a": {
            "DRG": len(unique_drug_ids_a),
            "GEN": len(unique_gene_ids_a),
            "PHE": len(unique_phe_ids_a),
        },
        "unique_counts_b": {
            "DRG": len(unique_drug_ids_b),
            "GEN": len(unique_gene_ids_b),
            "PHE": len(unique_phe_ids_b),
        },
        "type_counts":     type_counts,
        "relation_counts": relation_counts,
        "status_counts":   status_counts,
    },
    "nodes": nodes,
    "edges": edges,
}

total_nodes = len(nodes)
total_edges = len(edges)
print(f"\n  Total nodes: {total_nodes}  |  Total edges: {total_edges}")
print(f"  Status breakdown: {status_counts}")


# ── Step 7: Render template ────────────────────────────────────────────

template_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "compare_template.html",
)

with open(template_path, "r", encoding="utf-8") as f:
    template = f.read()

output = (
    DISEASE_A_QUERY.replace(" ", "_")
    + "_vs_"
    + DISEASE_B_QUERY.replace(" ", "_")
    + ".html"
)

html = template.replace(
    "__GRAPH_DATA__",
    json.dumps(graph_data, ensure_ascii=False, default=str),
)

with open(output, "w", encoding="utf-8") as f:
    f.write(html)

print(f"\nSaved -> {output}")
print(f"Open:    open {output}")