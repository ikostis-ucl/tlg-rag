#!/usr/bin/env python3
"""Compare any AGE thread graph (old typed-edge `ted` or new `tegl`) against HoH gold.

SCRATCH TOOL. Generalizes compare_threads_tegl.py so the SAME metric can score the
old typed-edge architecture and the new single-edge architecture side by side.

Thread membership is the union of a configurable set of EVENT->EVENT edge labels
(``--thread-edges``): SAME_THREAD for the lite graph, or SUPERSEDES,AMENDED_BY,
STABLE_WITH for the old graph. Everything downstream is edge-type-agnostic: we take
connected components over those edges as "threads", then measure
  (A) EVENT extraction,
  (B) thread reconstruction (purity / fragmentation / contamination / pair recall+precision),
  (C) the structural as-of-query boundary hit rate, collapsing each component to the
      state closest at-or-before the query timestamp via the live retriever's
      ``_select_closest_event``.

[C] is a STRUCTURAL ceiling: it asks whether the graph's thread components support
recovering the as-of-query boundary by timepoint, independent of which production
retriever (typed-chain collapse vs lite collapse) actually runs. This makes old and
new comparable on identical footing.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path

import psycopg
from dateutil import parser as dateutil_parser

from app.inference.local_retriever import LocalRetriever, _CandidateEvent


def _load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def _parse_dt(value):
    if not value:
        return None
    try:
        return dateutil_parser.parse(value).replace(tzinfo=None)
    except Exception:
        return None


def _unq(v):
    if v is None:
        return None
    s = str(v)
    return s[1:-1] if len(s) >= 2 and s[0] == '"' and s[-1] == '"' else s


def _cypher(cur, graph, query, ncols):
    cols = ", ".join(f"c{i} agtype" for i in range(ncols))
    cur.execute(f"SELECT * FROM cypher('{graph}', $kg$ {query} $kg$) AS ({cols});")
    return cur.fetchall()


@dataclass
class Gold:
    vid: str
    thread: int
    depth: int
    padded: bool
    ts_raw: str
    dt: datetime
    text: str


def load_gold(cur, collection):
    cur.execute(
        f"SELECT m.vector_id::text, m.data, v.text "
        f"FROM {collection}_metadata m LEFT JOIN {collection} v ON m.vector_id = v.id"
    )
    gold = {}
    for vid, data, vtext in cur.fetchall():
        d = data if isinstance(data, dict) else json.loads(data)
        if "thread_root_rank" not in d:
            continue
        ts = d.get("last_modified_time")
        gold[vid] = Gold(vid, int(d["thread_root_rank"]), int(d["thread_depth"]),
                         str(d.get("is_padded")).lower() == "true", ts, _parse_dt(ts), vtext or "")
    return gold


def load_constructed(cur, graph, thread_edge_labels):
    cur.execute("LOAD 'age'; SET search_path=ag_catalog,public;")
    events = {}
    for evid, text, iso in _cypher(
        cur, graph,
        "MATCH (e:EVENT) OPTIONAL MATCH (e)-[:OCCURRED_ON]->(t:TIMEPOINT) "
        "RETURN e.evidence_id, e.text, t.iso_datetime", 3,
    ):
        evid = _unq(evid)
        if evid is None:
            continue
        events[evid] = {"text": _unq(text) or "", "iso": _unq(iso)}
    same_thread = []
    for label in thread_edge_labels:
        for a, b in _cypher(cur, graph,
                            f"MATCH (a:EVENT)-[:{label}]->(b:EVENT) "
                            f"RETURN a.evidence_id, b.evidence_id", 2):
            a, b = _unq(a), _unq(b)
            if a and b and a != b:
                same_thread.append((a, b))
    return events, same_thread


def components(nodes, adjacency):
    nodes = set(nodes)
    seen, comps = set(), []
    for start in nodes:
        if start in seen:
            continue
        seen.add(start)
        q, comp = deque([start]), set()
        while q:
            n = q.popleft()
            comp.add(n)
            for m in adjacency.get(n, ()):
                if m in nodes and m not in seen:
                    seen.add(m)
                    q.append(m)
        comps.append(comp)
    return comps


def candidate(evid, events):
    e = events.get(evid, {"text": "", "iso": None})
    return _CandidateEvent(event_id=evid, evidence_id=evid, text=e["text"],
                           source_evidence_id=None, iso_datetime=e["iso"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="hoh_eval")
    ap.add_argument("--collection", default="hoh_eval_collection")
    ap.add_argument("--graph", required=True)
    ap.add_argument("--thread-edges", default="SAME_THREAD",
                    help="comma-separated EVENT->EVENT edge labels defining thread membership")
    ap.add_argument("--host", default=os.environ.get("POSTGRES_HOST", "localhost"))
    ap.add_argument("--port", default=os.environ.get("POSTGRES_PORT", "5432"))
    ap.add_argument("--env-file", default="assets/env/.env")
    args = ap.parse_args()

    thread_labels = [s.strip() for s in args.thread_edges.split(",") if s.strip()]

    env = _load_env(Path(args.env_file))
    user = os.environ.get("POSTGRES_USER") or env.get("POSTGRES_USER")
    pw = os.environ.get("POSTGRES_PASSWORD") or env.get("POSTGRES_PASSWORD")
    cs = f"host={args.host} port={args.port} dbname={args.db} user={user} password={pw}"

    with psycopg.connect(cs, autocommit=True) as conn:
        with conn.cursor() as cur:
            gold = load_gold(cur, args.collection)
            events, same_thread = load_constructed(cur, args.graph, thread_labels)

    gold_ids = set(gold)
    gold_threads = defaultdict(set)
    for vid, g in gold.items():
        gold_threads[g.thread].add(vid)

    present = gold_ids & set(events)
    missing = gold_ids - set(events)

    adj = defaultdict(set)
    for a, b in same_thread:
        if a in gold_ids and b in gold_ids:
            adj[a].add(b)
            adj[b].add(a)
    comps = components(present, adj)
    comp_of = {v: i for i, c in enumerate(comps) for v in c}

    purity_num = purity_den = contaminated = 0
    for c in comps:
        labs = defaultdict(int)
        for v in c:
            labs[gold[v].thread] += 1
        purity_num += max(labs.values())
        purity_den += sum(labs.values())
        if len(labs) > 1:
            contaminated += 1
    thread_to_comps = defaultdict(set)
    for v in present:
        thread_to_comps[gold[v].thread].add(comp_of[v])
    fragmented = [t for t, cs in thread_to_comps.items() if len(cs) > 1]
    singletons = sum(1 for c in comps if len(c) == 1)

    gold_pairs = set()
    for t, vids in gold_threads.items():
        vids_present = [v for v in vids if v in present]
        for a, b in combinations(sorted(vids_present), 2):
            gold_pairs.add(frozenset((a, b)))
    built_pairs = set()
    for c in comps:
        for a, b in combinations(sorted(c), 2):
            built_pairs.add(frozenset((a, b)))
    tp = len(gold_pairs & built_pairs)
    pair_recall = tp / len(gold_pairs) if gold_pairs else None
    pair_prec = tp / len(built_pairs) if built_pairs else None

    total = hits = ties = contam_pick = wrong_same = no_cand = 0
    for vid, g in gold.items():
        if vid not in present or g.dt is None:
            continue
        total += 1
        comp = comps[comp_of[vid]]
        cands = [candidate(e, events) for e in comp]
        cands = [c for c in cands if c.iso_datetime and _parse_dt(c.iso_datetime) and _parse_dt(c.iso_datetime) <= g.dt]
        if not cands:
            no_cand += 1
            continue
        if sum(1 for c in cands if _parse_dt(c.iso_datetime) == g.dt) > 1:
            ties += 1
        chosen = LocalRetriever._select_closest_event(cands, bound="before", anchor_dt=g.dt)
        if chosen is None:
            no_cand += 1
        elif chosen.evidence_id == vid:
            hits += 1
        elif gold[chosen.evidence_id].thread != g.thread if chosen.evidence_id in gold else True:
            contam_pick += 1
        else:
            wrong_same += 1

    def pct(x, d):
        return round(x / d, 4) if d else None

    print("=" * 64)
    print(f"GRAPH: {args.graph}   (db={args.db})   thread_edges={thread_labels}")
    print("=" * 64)
    print(f"[A] extraction   gold={len(gold)}  present={len(present)}  missing={len(missing)}")
    print(f"[B] threads      gold_threads={len(gold_threads)}  built_components={len(comps)}  "
          f"singletons={singletons}")
    print(f"    purity={pct(purity_num, purity_den)}  contaminated_components={contaminated}  "
          f"fragmented_gold_threads={len(fragmented)}")
    print(f"    same-thread pair  recall={pair_recall}  precision={pair_prec}  "
          f"(gold_pairs={len(gold_pairs)}, built_pairs={len(built_pairs)})")
    print(f"[C] boundary     scored={total}  hits={hits}  accuracy={pct(hits, total)}")
    print(f"    misses -> contamination(foreign_thread)={contam_pick}  wrong_same_thread_state={wrong_same}  "
          f"no_state_at_or_before={no_cand}   ties_at_anchor={ties}")
    print("=" * 64)


if __name__ == "__main__":
    main()
