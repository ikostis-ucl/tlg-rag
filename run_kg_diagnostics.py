#!/usr/bin/env python3
"""KG-construction diagnostic tool for TLG-RAG (HoH sampler collections).

Compares a constructed AGE graph against the sampler ground truth encoded in the
metadata table (thread_root_rank / thread_depth / is_padded) and localizes where
graph construction goes wrong: event extraction, thread assignment, temporal
relation labeling, and the downstream boundary-retrieval consequence.

Ground truth model (from data_processing/app/utils/hoh_dataset_sampler.py)
    Each gold thread is a fixed-length chain of `max_depth+1` states, depth 0 the
    newest and increasing depth the older states. Trailing states may be padded
    (is_padded=True): a pad is an exact copy of the oldest real state with a
    timestamp shifted one month older. A consecutive pair (older=depth d+1 ->
    newer=depth d) is therefore
        STABLE_WITH  iff the older member is padded (same state, no change)
        SUPERSEDES   otherwise (two distinct real states, newer replaces older)

Each constructed EVENT node carries evidence_id == the metadata vector_id, so the
constructed graph joins to the gold with no ambiguity.

Outputs (written under --output-dir):
    kg_diag_report.json      aggregate accuracy metrics (reviewer-facing table)
    kg_diag_per_thread.csv   one diagnosis row per gold thread
    kg_diag_faults.json      concrete fault instances with evidence text

Usage:
    .venv/bin/python run_kg_diagnostics.py --db hoh_eval \
        --collection hoh_eval_collection --graph hoh_eval_collection_graph_tegl
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psycopg
from dateutil import parser as dateutil_parser

# Reuse the exact boundary-selection primitives the live retriever uses, so the
# boundary-impact section mirrors production behavior rather than approximating it.
from app.inference.local_retriever import LocalRetriever, _CandidateEvent, _parse_timepoint_datetime

MAX_FAULT_EXAMPLES = 40  # per category; overflow count is reported, never silently dropped.


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class GoldEntry:
    vector_id: str
    thread: int
    depth: int
    padded: bool
    answer: str
    evidence: str
    ts_raw: str | None
    dt: datetime | None


@dataclass
class ConstructedEvent:
    evidence_id: str
    text: str
    iso: str | None
    dt: datetime | None


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = dateutil_parser.parse(value)
        return dt.replace(tzinfo=None)
    except Exception:
        return None


def _unquote(agtype_value) -> str | None:
    if agtype_value is None:
        return None
    s = str(agtype_value)
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def _cypher(cur, graph: str, query: str, ncols: int) -> list[tuple]:
    cols = ", ".join(f"c{i} agtype" for i in range(ncols))
    cur.execute(f"SELECT * FROM cypher('{graph}', $kg$ {query} $kg$) AS ({cols});")
    return cur.fetchall()


def load_gold(cur, collection: str) -> dict[str, GoldEntry]:
    cur.execute(
        f"SELECT m.vector_id::text, m.data, v.text "
        f"FROM {collection}_metadata m LEFT JOIN {collection} v ON m.vector_id = v.id"
    )
    gold: dict[str, GoldEntry] = {}
    for vid, data, vtext in cur.fetchall():
        d = data if isinstance(data, dict) else json.loads(data)
        if "thread_root_rank" not in d:
            continue
        ts_raw = d.get("last_modified_time")
        gold[vid] = GoldEntry(
            vector_id=vid,
            thread=int(d["thread_root_rank"]),
            depth=int(d["thread_depth"]),
            padded=str(d.get("is_padded")).lower() == "true",
            answer=str(d.get("answer") or ""),
            evidence=str(vtext or ""),
            ts_raw=ts_raw,
            dt=_parse_dt(ts_raw),
        )
    return gold


def load_constructed(cur, graph: str):
    cur.execute("LOAD 'age'; SET search_path=ag_catalog,public;")

    events: dict[str, ConstructedEvent] = {}
    rows = _cypher(
        cur, graph,
        "MATCH (e:EVENT) OPTIONAL MATCH (e)-[:OCCURRED_ON]->(t:TIMEPOINT) "
        "RETURN e.evidence_id, e.text, t.iso_datetime", 3,
    )
    for evid, text, iso in rows:
        evid = _unquote(evid)
        if evid is None:
            continue
        iso_s = _unquote(iso)
        events[evid] = ConstructedEvent(evid, _unquote(text) or "", iso_s, _parse_dt(iso_s))

    edges: dict[str, list[tuple[str, str]]] = {}
    for rel in ("SUPERSEDES", "STABLE_WITH", "AMENDED_BY"):
        rows = _cypher(cur, graph, f"MATCH (a:EVENT)-[:{rel}]->(b:EVENT) "
                                   f"RETURN a.evidence_id, b.evidence_id", 2)
        edges[rel] = [(_unquote(a), _unquote(b)) for a, b in rows if _unquote(a) and _unquote(b)]

    entity_links: dict[str, list[tuple[str, str]]] = {}
    for label, rel in (("ACTOR", "IS_INVOLVED_IN"), ("DETAIL", "IS_DETAIL_OF")):
        rows = _cypher(cur, graph, f"MATCH (n:{label})-[:{rel}]->(e:EVENT) "
                                   f"RETURN n.id, e.evidence_id", 2)
        entity_links[label] = [(_unquote(n), _unquote(e)) for n, e in rows if _unquote(n) and _unquote(e)]

    return events, edges, entity_links


# --------------------------------------------------------------------------- #
# Gold structure helpers
# --------------------------------------------------------------------------- #
def build_gold_threads(gold: dict[str, GoldEntry]):
    threads: dict[int, dict[int, str]] = defaultdict(dict)  # thread -> depth -> vid
    for vid, g in gold.items():
        threads[g.thread][g.depth] = vid

    # Gold consecutive pairs (undirected key -> (older_vid, newer_vid, type)).
    gold_pairs: dict[frozenset[str], tuple[str, str, str]] = {}
    for t, dmap in threads.items():
        depths = sorted(dmap)
        for i in range(len(depths) - 1):
            newer = dmap[depths[i]]
            older = dmap[depths[i + 1]]
            typ = "STABLE_WITH" if gold[older].padded else "SUPERSEDES"
            gold_pairs[frozenset((older, newer))] = (older, newer, typ)
    return threads, gold_pairs


def connected_components(nodes, adjacency: dict[str, set[str]]) -> list[set[str]]:
    nodes = set(nodes)
    seen: set[str] = set()
    comps: list[set[str]] = []
    for start in nodes:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: set[str] = set()
        while stack:
            n = stack.pop()
            comp.add(n)
            for nb in adjacency.get(n, ()):  # only traverse within `nodes`
                if nb in nodes and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


# --------------------------------------------------------------------------- #
# Analyses
# --------------------------------------------------------------------------- #
def analyze_extraction(gold, events, faults):
    gold_ids, ev_ids = set(gold), set(events)
    missing = sorted(gold_ids - ev_ids)
    extra = sorted(ev_ids - gold_ids)
    for vid in missing[:MAX_FAULT_EXAMPLES]:
        faults["missing_event"].append({"vector_id": vid, "thread": gold[vid].thread,
                                        "depth": gold[vid].depth, "evidence": gold[vid].evidence})
    return {
        "gold_entries": len(gold_ids),
        "constructed_events": len(ev_ids),
        "missing_events": len(missing),
        "events_not_in_gold": len(extra),
    }


def analyze_threads(gold, events, edges, entity_links, faults):
    ev_ids = set(events) & set(gold)
    adj: dict[str, set[str]] = defaultdict(set)
    for rel in ("SUPERSEDES", "STABLE_WITH"):
        for a, b in edges[rel]:
            if a in ev_ids and b in ev_ids:
                adj[a].add(b)
                adj[b].add(a)
    comps = connected_components(ev_ids, adj)

    n_gold_threads = len({g.thread for g in gold.values()})
    singletons = sum(1 for c in comps if len(c) == 1)

    gold_thread_to_comps: dict[int, set[int]] = defaultdict(set)
    contaminated = 0
    purity_num = purity_den = 0
    for cid, members in enumerate(comps):
        labs = defaultdict(int)
        for m in members:
            labs[gold[m].thread] += 1
            gold_thread_to_comps[gold[m].thread].add(cid)
        if len(labs) > 1:
            contaminated += 1
            faults["contaminated_component"].append({
                "component_size": len(members),
                "gold_threads": sorted(labs),
                "members": [{"vector_id": m, "thread": gold[m].thread, "depth": gold[m].depth,
                             "evidence": gold[m].evidence[:160]} for m in sorted(members)],
            })
        purity_num += max(labs.values())
        purity_den += sum(labs.values())

    fragmented = [t for t, cs in gold_thread_to_comps.items() if len(cs) > 1]
    for t in sorted(fragmented)[:MAX_FAULT_EXAMPLES]:
        dmap = {gold[m].depth: m for m in ev_ids if gold[m].thread == t}
        faults["fragmented_thread"].append({
            "thread": t, "n_components": len(gold_thread_to_comps[t]),
            "states": [{"depth": d, "padded": gold[dmap[d]].padded,
                        "evidence": gold[dmap[d]].evidence[:160]} for d in sorted(dmap)],
        })

    # Entity dedup signal: entity nodes whose events span multiple gold threads.
    entity_span = {}
    for label in ("ACTOR", "DETAIL"):
        node_threads: dict[str, set[int]] = defaultdict(set)
        for node, evid in entity_links[label]:
            if evid in gold:
                node_threads[node].add(gold[evid].thread)
        over = [n for n, ts in node_threads.items() if len(ts) > 1]
        entity_span[label] = {"nodes": len(node_threads), "spanning_multi_thread": len(over)}
        for n in over[:MAX_FAULT_EXAMPLES // 2]:
            faults[f"entity_over_merge_{label.lower()}"].append(
                {"node_id": n, "gold_threads": sorted(node_threads[n])})

    return {
        "gold_threads": n_gold_threads,
        "constructed_components": len(comps),
        "singleton_events": singletons,
        "contaminated_components": contaminated,
        "fragmented_gold_threads": len(fragmented),
        "cluster_purity": round(purity_num / purity_den, 4) if purity_den else None,
        "component_size_hist": _hist([len(c) for c in comps]),
        "entity_span": entity_span,
    }, comps


def analyze_relations(gold, edges, gold_pairs, faults):
    ev_gold = set(gold)
    built: dict[frozenset[str], set[str]] = defaultdict(set)
    for rel in ("SUPERSEDES", "STABLE_WITH"):
        for a, b in edges[rel]:
            if a in ev_gold and b in ev_gold:
                built[frozenset((a, b))].add(rel)

    n_sup = sum(1 for _, _, t in gold_pairs.values() if t == "SUPERSEDES")
    n_stab = len(gold_pairs) - n_sup

    recalled = type_ok = 0
    for key, (older, newer, gtyp) in gold_pairs.items():
        if key in built:
            recalled += 1
            btypes = built[key]
            if btypes == {gtyp}:
                type_ok += 1
            else:
                faults["wrong_relation_type"].append({
                    "older": {"depth": gold[older].depth, "evidence": gold[older].evidence[:140]},
                    "newer": {"depth": gold[newer].depth, "evidence": gold[newer].evidence[:140]},
                    "gold_type": gtyp, "built_types": sorted(btypes)})
        else:
            faults["missing_relation"].append({
                "thread": gold[older].thread, "gold_type": gtyp,
                "older": {"depth": gold[older].depth, "evidence": gold[older].evidence[:140]},
                "newer": {"depth": gold[newer].depth, "evidence": gold[newer].evidence[:140]}})

    # Spurious built pairs (not gold-consecutive), classified.
    gold_keys = set(gold_pairs)
    spurious = same_nonadj = cross = 0
    for key in built:
        if key in gold_keys:
            continue
        spurious += 1
        a, b = tuple(key)
        same = gold[a].thread == gold[b].thread
        if same:
            same_nonadj += 1
        else:
            cross += 1
        if (cross + same_nonadj) <= MAX_FAULT_EXAMPLES:
            faults["spurious_relation"].append({
                "kind": "same_thread_nonadjacent" if same else "cross_thread",
                "types": sorted(built[key]),
                "a": {"thread": gold[a].thread, "depth": gold[a].depth, "evidence": gold[a].evidence[:120]},
                "b": {"thread": gold[b].thread, "depth": gold[b].depth, "evidence": gold[b].evidence[:120]}})

    # SUPERSEDES direction convention within gold threads (should be consistent).
    dir_o2n = dir_n2o = 0
    for a, b in edges["SUPERSEDES"]:
        if a in ev_gold and b in ev_gold and gold[a].thread == gold[b].thread:
            if gold[a].depth > gold[b].depth:
                dir_o2n += 1
            elif gold[a].depth < gold[b].depth:
                dir_n2o += 1

    return {
        "gold_consecutive_pairs": len(gold_pairs),
        "gold_supersedes": n_sup,
        "gold_stable_with": n_stab,
        "built_supersedes_edges": len(edges["SUPERSEDES"]),
        "built_stable_with_edges": len(edges["STABLE_WITH"]),
        "built_amended_by_edges": len(edges["AMENDED_BY"]),
        "gold_pairs_recalled": recalled,
        "gold_pair_recall": round(recalled / len(gold_pairs), 4) if gold_pairs else None,
        "recalled_type_correct": type_ok,
        "type_accuracy_over_recalled": round(type_ok / recalled, 4) if recalled else None,
        "spurious_pairs": spurious,
        "spurious_same_thread_nonadjacent": same_nonadj,
        "spurious_cross_thread": cross,
        "supersedes_direction_within_thread": {"older_to_newer": dir_o2n, "newer_to_older": dir_n2o},
    }


def analyze_boundary(gold, events, edges, threads, comps, faults):
    """Structural boundary-retrieval impact.

    For each real (non-padded) gold state s with timestamp tau and bound 'before',
    the gold-valid answer is the state(s) with the latest timestamp <= tau within
    the same gold thread. We run the retriever's boundary-collapse algorithm over
    the constructed connected component containing s (the graph structure the
    retriever would traverse after entity anchoring) and check whether the selected
    boundary state matches. Semantic reranking is excluded on purpose so the metric
    isolates temporal/structural correctness. Month-granularity ties (several states
    share tau) are reported separately, not scored as errors.
    """
    ev_gold = set(events) & set(gold)
    comp_of: dict[str, int] = {}
    for cid, members in enumerate(comps):
        for m in members:
            comp_of[m] = cid
    comp_members = {cid: members for cid, members in enumerate(comps)}

    stable_adj: dict[str, set[str]] = defaultdict(set)
    for a, b in edges["STABLE_WITH"]:
        if a in ev_gold and b in ev_gold:
            stable_adj[a].add(b)
            stable_adj[b].add(a)
    sup_pairs: set[tuple[str, str]] = set()  # (newer, older)
    for a, b in edges["SUPERSEDES"]:
        if a in ev_gold and b in ev_gold:
            sup_pairs.add((a, b))
    for older, newer in edges["AMENDED_BY"]:  # AMENDED_BY is the inverse of SUPERSEDES
        if older in ev_gold and newer in ev_gold:
            sup_pairs.add((newer, older))

    def cand(evid: str) -> _CandidateEvent:
        e = events[evid]
        return _CandidateEvent(event_id=evid, evidence_id=evid, text=e.text,
                               source_evidence_id=None, iso_datetime=e.iso)

    total = hits = ties = frag_miss = contaminated_pick = wrong_same = 0
    for t, dmap in threads.items():
        states = [(d, dmap[d]) for d in sorted(dmap) if dmap[d] in ev_gold and gold[dmap[d]].dt]
        for depth, vid in states:
            if gold[vid].padded:
                continue  # probe only real states
            tau = gold[vid].dt
            eligible = [vv for _, vv in states if gold[vv].dt <= tau]
            if not eligible:
                continue
            latest_ts = max(gold[vv].dt for vv in eligible)
            gold_valid = {vv for vv in eligible if gold[vv].dt == latest_ts}
            total += 1
            if len(gold_valid) > 1:
                ties += 1

            comp = comp_members[comp_of[vid]]
            selected = _boundary_select(comp, cand, stable_adj, sup_pairs, bound="before", anchor=tau)
            primary = LocalRetriever._select_closest_event(selected, bound="before", anchor_dt=tau) \
                if selected else None
            primary_id = primary.event_id if primary else None

            if primary_id in gold_valid:
                hits += 1
            else:
                if not (gold_valid & set(comp)):
                    frag_miss += 1
                    reason = "gold_state_absent_from_component(fragmentation)"
                elif primary_id is not None and (primary_id not in gold or gold[primary_id].thread != t):
                    contaminated_pick += 1
                    reason = "picked_foreign_thread_state(contamination)"
                else:
                    wrong_same += 1
                    reason = "wrong_same_thread_state(direction/stable/tie)"
                if len(faults["boundary_failure"]) < MAX_FAULT_EXAMPLES:
                    picked_text = events[primary_id].text[:120] if primary_id in events else None
                    faults["boundary_failure"].append({
                        "thread": t, "probe_depth": depth, "tau": gold[vid].ts_raw, "reason": reason,
                        "gold_valid": [{"depth": gold[g].depth, "evidence": gold[g].evidence[:120]}
                                       for g in sorted(gold_valid)],
                        "picked": None if primary_id is None else {
                            "in_thread": primary_id in gold and gold[primary_id].thread == t,
                            "evidence": picked_text},
                    })

    return {
        "probes": total,
        "boundary_hits": hits,
        "boundary_accuracy": round(hits / total, 4) if total else None,
        "probes_with_timestamp_ties": ties,
        "fail_fragmentation": frag_miss,
        "fail_contamination": contaminated_pick,
        "fail_wrong_same_thread": wrong_same,
    }


def _boundary_select(comp_ids, cand_fn, stable_adj, sup_pairs, bound, anchor):
    """Mirror of LocalRetriever._resolve_chain_boundaries over a fixed candidate set."""
    members = list(comp_ids)
    if len(members) <= 1:
        return [cand_fn(m) for m in members]

    local_stable = {m: {n for n in stable_adj.get(m, ()) if n in comp_ids} for m in members}
    stable_comps = connected_components(members, local_stable)
    rep_by_member: dict[str, str] = {}
    rep_events: dict[str, _CandidateEvent] = {}
    for sc in stable_comps:
        comp_events = [cand_fn(m) for m in sc]
        rep = LocalRetriever._select_closest_event(comp_events, bound=bound, anchor_dt=anchor)
        if rep is None:
            continue
        rep_events[rep.event_id] = rep
        for m in sc:
            rep_by_member[m] = rep.event_id
    if not rep_events:
        return []

    outgoing: dict[str, set[str]] = defaultdict(set)
    incoming: dict[str, set[str]] = defaultdict(set)
    chain_adj: dict[str, set[str]] = {r: set() for r in rep_events}
    for newer, older in sup_pairs:
        rn, ro = rep_by_member.get(newer), rep_by_member.get(older)
        if not rn or not ro or rn == ro:
            continue
        outgoing[rn].add(ro)
        incoming[ro].add(rn)
        chain_adj[rn].add(ro)
        chain_adj[ro].add(rn)

    selected: list[_CandidateEvent] = []
    for chain in connected_components(list(rep_events), chain_adj):
        member_ids = [r for r in chain if r in rep_events]
        if not member_ids:
            continue
        if bound == "before":
            boundary = [r for r in member_ids if not incoming.get(r)]
        else:
            boundary = [r for r in member_ids if not outgoing.get(r)]
        pool = boundary or member_ids
        chosen = LocalRetriever._select_closest_event([rep_events[r] for r in pool],
                                                       bound=bound, anchor_dt=anchor)
        # Mirror the retriever's wrong-side correction: if the boundary pick lands
        # on the wrong side of the anchor, re-select the closest state from ALL
        # members of the chain component.
        if chosen is not None and anchor is not None and chosen.iso_datetime:
            cdt = _parse_timepoint_datetime(chosen.iso_datetime)
            if cdt is not None:
                wrong = (bound == "before" and cdt > anchor) or (bound == "after" and cdt < anchor)
                if wrong:
                    chosen = LocalRetriever._select_closest_event(
                        [rep_events[r] for r in member_ids], bound=bound, anchor_dt=anchor)
        if chosen is not None:
            selected.append(chosen)
    return selected


# --------------------------------------------------------------------------- #
# Per-thread table + reporting
# --------------------------------------------------------------------------- #
def per_thread_rows(gold, events, edges, threads, comps):
    ev_gold = set(events) & set(gold)
    comp_of: dict[str, int] = {}
    for cid, members in enumerate(comps):
        for m in members:
            comp_of[m] = cid
    built: dict[frozenset[str], set[str]] = defaultdict(set)
    for rel in ("SUPERSEDES", "STABLE_WITH"):
        for a, b in edges[rel]:
            if a in ev_gold and b in ev_gold:
                built[frozenset((a, b))].add(rel)

    rows = []
    for t, dmap in sorted(threads.items()):
        vids = [dmap[d] for d in sorted(dmap) if dmap[d] in ev_gold]
        comps_hit = {comp_of[v] for v in vids}
        depths = sorted(dmap)
        tot = ok_present = ok_type = 0
        for i in range(len(depths) - 1):
            newer, older = dmap[depths[i]], dmap[depths[i + 1]]
            if newer not in ev_gold or older not in ev_gold:
                continue
            tot += 1
            key = frozenset((older, newer))
            gtyp = "STABLE_WITH" if gold[older].padded else "SUPERSEDES"
            if key in built:
                ok_present += 1
                if built[key] == {gtyp}:
                    ok_type += 1
        rows.append({
            "thread": t,
            "events_present": len(vids),
            "n_components": len(comps_hit),
            "fragmented": len(comps_hit) > 1,
            "gold_pairs": tot,
            "pairs_recalled": ok_present,
            "pairs_type_correct": ok_type,
        })
    return rows


def _hist(sizes):
    h = defaultdict(int)
    for s in sizes:
        h[s] += 1
    return {str(k): v for k, v in sorted(h.items())}


def _count_nonmonotonic(gold, threads):
    n = 0
    for t, dmap in threads.items():
        depths = sorted(dmap)
        dts = [gold[dmap[d]].dt for d in depths]
        if any(dts[i] is not None and dts[i + 1] is not None and dts[i] < dts[i + 1]
               for i in range(len(dts) - 1)):
            n += 1
    return n


def _print_summary(r):
    def line(k, v):
        print(f"  {k:<42} {v}")
    print("=" * 68)
    print(f"KG DIAGNOSTIC  db={r['db']}  graph={r['graph']}")
    print("=" * 68)
    print("A. EXTRACTION")
    for k, v in r["A_extraction"].items():
        line(k, v)
    print("B. THREAD ASSIGNMENT")
    for k, v in r["B_thread_assignment"].items():
        if k not in ("component_size_hist", "entity_span"):
            line(k, v)
    print("C. RELATION LABELING")
    for k, v in r["C_relation_labeling"].items():
        line(k, v)
    print("D. BOUNDARY RETRIEVAL (structural, semantic rerank excluded)")
    for k, v in r["D_boundary_retrieval"].items():
        line(k, v)
    print("DATA QUALITY")
    for k, v in r["data_quality"].items():
        line(k, v)


def main():
    ap = argparse.ArgumentParser(description="TLG-RAG KG-construction diagnostic")
    ap.add_argument("--db", default="hoh_eval")
    ap.add_argument("--collection", default="hoh_eval_collection")
    ap.add_argument("--graph", default="hoh_eval_collection_graph_tegl")
    ap.add_argument("--host", default=os.environ.get("POSTGRES_HOST", "localhost"))
    ap.add_argument("--port", default=os.environ.get("POSTGRES_PORT", "5432"))
    ap.add_argument("--env-file", default="assets/env/.env")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    env = _load_env(Path(args.env_file))
    user = os.environ.get("POSTGRES_USER") or env.get("POSTGRES_USER")
    password = os.environ.get("POSTGRES_PASSWORD") or env.get("POSTGRES_PASSWORD")
    conn_str = f"host={args.host} port={args.port} dbname={args.db} user={user} password={password}"

    out_dir = Path(args.output_dir or f"data/output/{args.collection}/kg_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    faults: dict[str, list] = defaultdict(list)
    with psycopg.connect(conn_str, autocommit=True) as conn:
        with conn.cursor() as cur:
            gold = load_gold(cur, args.collection)
        with conn.cursor() as cur:
            events, edges, entity_links = load_constructed(cur, args.graph)

    threads, gold_pairs = build_gold_threads(gold)
    extraction = analyze_extraction(gold, events, faults)
    thread_stats, comps = analyze_threads(gold, events, edges, entity_links, faults)
    relations = analyze_relations(gold, edges, gold_pairs, faults)
    boundary = analyze_boundary(gold, events, edges, threads, comps, faults)
    ts_nonmono = _count_nonmonotonic(gold, threads)

    report = {
        "db": args.db, "collection": args.collection, "graph": args.graph,
        "A_extraction": extraction,
        "B_thread_assignment": thread_stats,
        "C_relation_labeling": relations,
        "D_boundary_retrieval": boundary,
        "data_quality": {"threads_nonmonotonic_ts_vs_depth": ts_nonmono,
                         "n_threads": len(threads)},
        "fault_counts": {k: len(v) for k, v in faults.items()},
        "fault_example_cap": MAX_FAULT_EXAMPLES,
    }

    (out_dir / "kg_diag_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "kg_diag_faults.json").write_text(json.dumps({k: v for k, v in faults.items()}, indent=2))
    rows = per_thread_rows(gold, events, edges, threads, comps)
    with (out_dir / "kg_diag_per_thread.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    _print_summary(report)
    print(f"\nArtifacts written to {out_dir}/")
    print("  kg_diag_report.json  kg_diag_per_thread.csv  kg_diag_faults.json")


if __name__ == "__main__":
    main()
