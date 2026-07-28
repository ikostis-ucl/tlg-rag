#!/usr/bin/env python3
"""Build the GOLDEN (perfect-construction) HoH graph for ceiling experiments.

UNCOMMITTED / SCRATCH TOOL (kept out of git via .git/info/exclude).

Purpose
-------
Construct an AGE graph that is perfect with respect to the sampler ground truth
(thread_root_rank / thread_depth / is_padded), then run the *unchanged* retrieval
and generation pipeline over it. Any remaining gap from a perfect score isolates
what the retrieval/generation stages lose even under an ideal graph, separate
from KG-construction errors.

What "golden" means here
------------------------
- EVENT nodes: all gold states, 1:1 (id = evidence_id = vector_id), real text.
- TIMEPOINT: one per distinct gold timestamp; every event OCCURRED_ON its gold
  last_modified_time (month granularity, exactly as the data provides it).
- Entities: for realism and so query-time anchor resolution behaves exactly as
  in production, we REUSE the real extracted ACTOR/DETAIL nodes (names, context,
  embeddings) from the source graph, but:
    * make them THREAD-LOCAL (a per-thread copy) so no entity is shared across
      gold threads  -> zero cross-thread contamination, and
    * link each thread's entities to ALL states of that thread  -> every thread
      is fully connected, so a query anchor gathers the whole chain (no
      fragmentation).
- Thread edges: consecutive gold states linked by a bidirectional SAME_THREAD
  edge, so each gold thread is exactly one connected component. TLG-RAG-Lite types
  no relations; the as-of-query state is chosen by TIMEPOINT at retrieval time.
- graph_node_embeddings: EVENT embeddings copied 1:1; each thread-local entity
  copy gets a copy of its source entity embedding (re-keyed to the golden graph),
  so anchor resolution finds them.

Residual imperfection (deliberately left in, it is a data/query property, not a
construction defect): when two distinct gold facts genuinely share an entity
name, their thread-local copies are identical, so a query naming that entity is
inherently ambiguous. The ceiling experiment is meant to surface exactly that.

Usage
-----
    .venv/bin/python scratch/build_golden_graph.py \
        --db hoh_eval --collection hoh_eval_collection \
        --source-graph hoh_eval_collection_graph_tegl \
        --golden-graph hoh_eval_collection_graph_tegl_golden

Then benchmark it with the normal pipeline (retrieval + generation):
    POSTGRES_DB=hoh_eval ... run_inference.py --mode benchmark \
        --collection-name hoh_eval_collection \
        --graph-name hoh_eval_collection_graph_tegl_golden --retriever-mode local
And/or validate perfection with the diagnostic:
    .venv/bin/python run_kg_diagnostics.py --graph hoh_eval_collection_graph_tegl_golden
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import psycopg


def load_env(env_path: Path) -> dict:
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def unq(v):
    if v is None:
        return None
    s = str(v)
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


class Builder:
    def __init__(self, conn, source_graph, golden_graph, embedding_model):
        self.conn = conn
        self.src = source_graph
        self.g = golden_graph
        self.model = embedding_model
        self.cur = conn.cursor()
        self.cur.execute("LOAD 'age'; SET search_path=ag_catalog,public;")

    def cy(self, graph, query, params=None, ncols=1):
        cols = ", ".join(f"c{i} agtype" for i in range(ncols))
        if params is None:
            self.cur.execute(f"SELECT * FROM cypher('{graph}', $$ {query} $$) AS ({cols});")
        else:
            self.cur.execute(
                f"SELECT * FROM cypher('{graph}', $$ {query} $$, %s) AS ({cols});",
                (json.dumps(params),),
            )
        return self.cur.fetchall()

    # ---- graph lifecycle ----
    def reset_graph(self):
        self.cur.execute("SELECT 1 FROM ag_graph WHERE name=%s", (self.g,))
        if self.cur.fetchone():
            self.cur.execute("SELECT drop_graph(%s, true)", (self.g,))
        self.cur.execute("SELECT create_graph(%s)", (self.g,))
        self.cur.execute("DELETE FROM graph_node_embeddings WHERE graph_name=%s", (self.g,))

    # ---- embeddings ----
    def copy_event_embeddings(self):
        self.cur.execute(
            """
            INSERT INTO graph_node_embeddings
                (graph_name, node_id, node_label, node_text, embedding_model, embedding, updated_at)
            SELECT %s, node_id, node_label, node_text, embedding_model, embedding, now()
            FROM graph_node_embeddings
            WHERE graph_name=%s AND node_label='EVENT' AND embedding_model=%s
            ON CONFLICT (graph_name, node_id, embedding_model) DO NOTHING
            """,
            (self.g, self.src, self.model),
        )

    def fetch_source_entity_embeddings(self):
        self.cur.execute(
            """
            SELECT node_id, node_label, node_text, embedding::text
            FROM graph_node_embeddings
            WHERE graph_name=%s AND node_label IN ('ACTOR','DETAIL') AND embedding_model=%s
            """,
            (self.src, self.model),
        )
        out = {}
        for nid, label, text, emb in self.cur.fetchall():
            out[nid] = (label, text, emb)
        return out

    def insert_entity_embedding(self, node_id, label, text, emb_text):
        self.cur.execute(
            """
            INSERT INTO graph_node_embeddings
                (graph_name, node_id, node_label, node_text, embedding_model, embedding, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s::vector, now())
            ON CONFLICT (graph_name, node_id, embedding_model) DO NOTHING
            """,
            (self.g, node_id, label, text, self.model, emb_text),
        )

    # ---- source reads ----
    def fetch_entity_links(self, label, rel, value_field):
        rows = self.cy(
            self.src,
            f"MATCH (n:{label})-[:{rel}]->(e:EVENT) "
            f"RETURN n.id, n.{value_field}, n.normalized_key, n.context_text, e.evidence_id",
            ncols=5,
        )
        links = []
        for nid, val, nkey, ctx, evid in rows:
            links.append((unq(nid), unq(val), unq(nkey), unq(ctx), unq(evid)))
        return links


def main():
    ap = argparse.ArgumentParser(description="Build golden HoH graph")
    ap.add_argument("--db", default="hoh_eval")
    ap.add_argument("--collection", default="hoh_eval_collection")
    ap.add_argument("--source-graph", default="hoh_eval_collection_graph_tegl")
    ap.add_argument("--golden-graph", default="hoh_eval_collection_graph_tegl_golden")
    ap.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--host", default=os.environ.get("POSTGRES_HOST", "localhost"))
    ap.add_argument("--port", default=os.environ.get("POSTGRES_PORT", "5432"))
    ap.add_argument("--env-file", default="assets/env/.env")
    args = ap.parse_args()

    env = load_env(Path(args.env_file))
    user = os.environ.get("POSTGRES_USER") or env.get("POSTGRES_USER")
    pw = os.environ.get("POSTGRES_PASSWORD") or env.get("POSTGRES_PASSWORD")
    cs = f"host={args.host} port={args.port} dbname={args.db} user={user} password={pw}"

    with psycopg.connect(cs, autocommit=True) as conn:
        with conn.cursor() as mcur:
            # ---- GOLD ----
            mcur.execute(
                f"SELECT m.vector_id::text, m.data, v.text "
                f"FROM {args.collection}_metadata m LEFT JOIN {args.collection} v ON m.vector_id=v.id"
            )
            gold = {}
            for vid, data, vtext in mcur.fetchall():
                d = data if isinstance(data, dict) else json.loads(data)
                if "thread_root_rank" not in d:
                    continue
                gold[vid] = {
                    "thread": int(d["thread_root_rank"]),
                    "depth": int(d["thread_depth"]),
                    "padded": str(d.get("is_padded")).lower() == "true",
                    "text": (vtext or ""),
                    "ts": d.get("last_modified_time"),
                }

        threads = defaultdict(dict)  # thread -> depth -> vid
        for vid, g in gold.items():
            threads[g["thread"]][g["depth"]] = vid

        b = Builder(conn, args.source_graph, args.golden_graph, args.embedding_model)
        print(f"Resetting golden graph '{args.golden_graph}' ...")
        b.reset_graph()

        # ---- EVENT nodes + embeddings ----
        print(f"Creating {len(gold)} EVENT nodes ...")
        for vid, g in gold.items():
            b.cy(b.g, "CREATE (:EVENT {id:$id, text:$text, evidence_id:$eid, collection:$coll})",
                 {"id": vid, "text": g["text"], "eid": vid, "coll": args.collection})
        b.copy_event_embeddings()

        # ---- TIMEPOINT nodes + OCCURRED_ON ----
        ts_values = sorted({g["ts"] for g in gold.values() if g["ts"]})
        ts_to_id = {}
        for iso in ts_values:
            tp_id = "tp_" + re.sub(r"[^0-9A-Za-z]", "_", iso)
            ts_to_id[iso] = tp_id
            b.cy(b.g, "CREATE (:TIMEPOINT {id:$id, iso_datetime:$iso, granularity:$gran})",
                 {"id": tp_id, "iso": iso, "gran": "month"})
        print(f"Created {len(ts_to_id)} TIMEPOINT nodes; linking OCCURRED_ON ...")
        for vid, g in gold.items():
            if not g["ts"]:
                continue
            b.cy(b.g,
                 "MATCH (e:EVENT {evidence_id:$eid}), (t:TIMEPOINT {id:$tid}) CREATE (e)-[:OCCURRED_ON]->(t)",
                 {"eid": vid, "tid": ts_to_id[g["ts"]]})

        # ---- Entities: thread-local, fully connected within thread ----
        print("Reading source entity links ...")
        actor_links = b.fetch_entity_links("ACTOR", "IS_INVOLVED_IN", "name")
        detail_links = b.fetch_entity_links("DETAIL", "IS_DETAIL_OF", "value")
        src_emb = b.fetch_source_entity_embeddings()

        # thread -> label -> real_id -> (value, nkey, ctx)
        per_thread_entities = defaultdict(lambda: {"ACTOR": {}, "DETAIL": {}})
        for links, label in ((actor_links, "ACTOR"), (detail_links, "DETAIL")):
            for nid, val, nkey, ctx, evid in links:
                if evid not in gold or nid is None:
                    continue
                t = gold[evid]["thread"]
                per_thread_entities[t][label][nid] = (val or "", nkey or "", ctx or "")

        rel_for = {"ACTOR": "IS_INVOLVED_IN", "DETAIL": "IS_DETAIL_OF"}
        n_entities = n_ent_links = 0
        print("Creating thread-local entities and linking to all thread states ...")
        for t, dmap in threads.items():
            thread_vids = list(dmap.values())
            for label in ("ACTOR", "DETAIL"):
                for real_id, (val, nkey, ctx) in per_thread_entities[t][label].items():
                    local_id = f"{real_id}__t{t}"
                    b.cy(b.g,
                         f"CREATE (:{label} {{id:$id, value:$val, name:$val, normalized_key:$nkey, context_text:$ctx}})",
                         {"id": local_id, "val": val, "nkey": nkey, "ctx": ctx})
                    n_entities += 1
                    if real_id in src_emb:
                        _, etext, emb = src_emb[real_id]
                        b.insert_entity_embedding(local_id, label, etext or val, emb)
                    for vid in thread_vids:
                        b.cy(b.g,
                             f"MATCH (n:{label} {{id:$nid}}), (e:EVENT {{evidence_id:$eid}}) "
                             f"CREATE (n)-[:{rel_for[label]}]->(e)",
                             {"nid": local_id, "eid": vid})
                        n_ent_links += 1
        print(f"  {n_entities} thread-local entity nodes, {n_ent_links} entity->event links")

        # ---- Thread-membership edges (TLG-RAG-Lite) ----
        # A thread is one SAME_THREAD connected component. Golden = every gold thread
        # perfectly connected, so we link consecutive gold states with a bidirectional
        # SAME_THREAD edge (a spanning path makes the whole thread one component).
        # Padded vs real no longer matters: the retriever collapses the component to
        # the state closest to the query timestamp regardless of edge type.
        print("Creating gold SAME_THREAD edges ...")
        n_same = 0
        for t, dmap in threads.items():
            depths = sorted(dmap)
            for i in range(len(depths) - 1):
                newer = dmap[depths[i]]
                older = dmap[depths[i + 1]]
                b.cy(b.g,
                     "MATCH (a:EVENT {evidence_id:$n}), (c:EVENT {evidence_id:$o}) "
                     "CREATE (a)-[:SAME_THREAD]->(c), (c)-[:SAME_THREAD]->(a)",
                     {"n": newer, "o": older})
                n_same += 1
        print(f"  {n_same} SAME_THREAD pairs (bidirectional)")

        print("\nGolden graph built:")
        print(f"  db={args.db} graph={args.golden_graph}")
        print(f"  events={len(gold)} threads={len(threads)} timepoints={len(ts_to_id)}")
        print("Validate with:")
        print(f"  .venv/bin/python run_kg_diagnostics.py --db {args.db} "
              f"--collection {args.collection} --graph {args.golden_graph}")


if __name__ == "__main__":
    main()
