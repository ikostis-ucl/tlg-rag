#!/usr/bin/env python3
"""KG-construction diagnostic tool for TLG-RAG (HoH sampler collections).

Compares a constructed AGE graph against the sampler ground truth encoded in the
metadata table (thread_root_rank / thread_depth / is_padded) and localizes where
graph construction goes wrong: event extraction, thread assignment, thread-link
structure, and the downstream boundary-retrieval consequence.

Graph model (current TLG-RAG design)
    Events are grouped into subject threads by embedding similarity and, within a
    thread, spliced onto one time-ordered chain by a single untyped, bidirectional
    SAME_THREAD edge to each temporal neighbor (app/kg_generation/event_linking/
    same_thread_linker.py). There are no typed state-transition edges
    (SUPERSEDES / STABLE_WITH / AMENDED_BY); the as-of-query state is chosen at
    retrieval time by TIMEPOINT proximity over the SAME_THREAD connected component,
    mirrored here in section D.

Ground truth model (from data_processing/app/utils/hoh_dataset_sampler.py)
    Each gold thread is a fixed-length chain of `max_depth+1` states, depth 0 the
    newest and increasing depth the older states. Trailing states may be padded
    (is_padded=True): a pad is an exact copy of the oldest real state with a
    timestamp shifted one month older. Consecutive gold states (depth d+1 -> d)
    are the pairs the SAME_THREAD chain is expected to link directly; the padded
    vs real distinction no longer changes construction (edges are untyped) and is
    reported only as context.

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

# Reuse the exact boundary-selection primitive the live retriever uses, so the
# boundary-impact section mirrors production behavior rather than approximating it.
from app.inference.local_retriever import LocalRetriever, _CandidateEvent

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
    """Load EVENT nodes, undirected SAME_THREAD links, and entity->event links.

    SAME_THREAD is stored as two directed rows per undirected link; we return the
    raw directed rows and let each analysis fold them to an undirected relation.
    """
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

    rows = _cypher(cur, graph, "MATCH (a:EVENT)-[:SAME_THREAD]->(b:EVENT) "
                               "RETURN a.evidence_id, b.evidence_id", 2)
    same_thread: list[tuple[str, str]] = [
        (_unquote(a), _unquote(b)) for a, b in rows if _unquote(a) and _unquote(b)
    ]

    entity_links: dict[str, list[tuple[str, str]]] = {}
    for label, rel in (("ACTOR", "IS_INVOLVED_IN"), ("DETAIL", "IS_DETAIL_OF")):
        rows = _cypher(cur, graph, f"MATCH (n:{label})-[:{rel}]->(e:EVENT) "
                                   f"RETURN n.id, e.evidence_id", 2)
        entity_links[label] = [(_unquote(n), _unquote(e)) for n, e in rows if _unquote(n) and _unquote(e)]

    return events, same_thread, entity_links


# --------------------------------------------------------------------------- #
# Gold structure helpers
# --------------------------------------------------------------------------- #
def build_gold_threads(gold: dict[str, GoldEntry]):
    threads: dict[int, dict[int, str]] = defaultdict(dict)  # thread -> depth -> vid
    for vid, g in gold.items():
        threads[g.thread][g.depth] = vid

    # Gold consecutive pairs (undirected key -> (older_vid, newer_vid, type)).
    # `type` is retained only as reporting context; construction is untyped.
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


def _undirected_same_thread(same_thread, allowed: set[str]) -> set[frozenset]:
    built: set[frozenset] = set()
    for a, b in same_thread:
        if a != b and a in allowed and b in allowed:
            built.add(frozenset((a, b)))
    return built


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


def analyze_threads(gold, events, same_thread, entity_links, faults):
    ev_ids = set(events) & set(gold)
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in same_thread:
        if a in ev_ids and b in ev_ids and a != b:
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


def analyze_link_structure(gold, same_thread, gold_pairs, faults):
    """SAME_THREAD is untyped, so we score chain well-formedness, not edge types.

    gold_pair_link_recall  fraction of gold-consecutive state pairs joined by a
                           direct SAME_THREAD edge (ideal time-ordered chain = 1.0).
    spurious edges         SAME_THREAD links between events that are NOT gold-
                           consecutive, split into same-thread chords (a
                           within-thread shortcut the interjection should have
                           removed) and cross-thread links (two gold threads fused).
    """
    ev_gold = set(gold)
    built = _undirected_same_thread(same_thread, ev_gold)
    gold_keys = set(gold_pairs)
    directly_linked = sum(1 for k in gold_keys if k in built)

    n_sup = sum(1 for _, _, ty in gold_pairs.values() if ty == "SUPERSEDES")
    n_stab = len(gold_pairs) - n_sup

    spurious = same_nonadj = cross = 0
    for key in built:
        if key in gold_keys:
            continue
        spurious += 1
        a, b = tuple(key)
        same = gold[a].thread == gold[b].thread
        if same:
            same_nonadj += 1
            cat = "spurious_same_thread_chord"
        else:
            cross += 1
            cat = "spurious_cross_thread_link"
        if (same_nonadj + cross) <= MAX_FAULT_EXAMPLES:
            faults[cat].append({
                "a": {"thread": gold[a].thread, "depth": gold[a].depth, "evidence": gold[a].evidence[:120]},
                "b": {"thread": gold[b].thread, "depth": gold[b].depth, "evidence": gold[b].evidence[:120]}})

    for key, (older, newer, gtyp) in gold_pairs.items():
        if key not in built and len(faults["gold_pair_not_linked"]) < MAX_FAULT_EXAMPLES:
            faults["gold_pair_not_linked"].append({
                "thread": gold[older].thread, "gold_type": gtyp,
                "older": {"depth": gold[older].depth, "evidence": gold[older].evidence[:140]},
                "newer": {"depth": gold[newer].depth, "evidence": gold[newer].evidence[:140]}})

    return {
        "same_thread_edges_undirected": len(built),
        "gold_consecutive_pairs": len(gold_pairs),
        "gold_pairs_directly_linked": directly_linked,
        "gold_pair_link_recall": round(directly_linked / len(gold_pairs), 4) if gold_pairs else None,
        "gold_supersedes_pairs": n_sup,
        "gold_stable_with_pairs": n_stab,
        "spurious_direct_edges": spurious,
        "spurious_same_thread_nonadjacent": same_nonadj,
        "spurious_cross_thread": cross,
    }


def analyze_boundary(gold, events, threads, comps, faults):
    """Structural boundary-retrieval impact under the SAME_THREAD chain model.

    For each real (non-padded) gold state s with timestamp tau and bound 'before',
    the gold-valid answer is the state(s) with the latest timestamp <= tau within
    the same gold thread. We reproduce the retriever's collapse
    (LocalRetriever._resolve_chain_boundaries): recover the SAME_THREAD connected
    component containing s and keep the single event closest to tau on the 'before'
    side via LocalRetriever._select_closest_event. Semantic reranking is excluded on
    purpose so the metric isolates temporal/structural correctness. Month-granularity
    ties (several states share tau) are reported separately, not scored as errors.
    """
    ev_gold = set(events) & set(gold)
    comp_of: dict[str, int] = {}
    for cid, members in enumerate(comps):
        for m in members:
            comp_of[m] = cid
    comp_members = {cid: members for cid, members in enumerate(comps)}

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
            component_events = [cand(m) for m in comp if m in events]
            primary = LocalRetriever._select_closest_event(
                component_events, bound="before", anchor_dt=tau) if component_events else None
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
                    reason = "wrong_same_thread_state(tie/timestamp)"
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


# --------------------------------------------------------------------------- #
# Per-thread table + reporting
# --------------------------------------------------------------------------- #
def per_thread_rows(gold, events, same_thread, threads, comps):
    ev_gold = set(events) & set(gold)
    comp_of: dict[str, int] = {}
    for cid, members in enumerate(comps):
        for m in members:
            comp_of[m] = cid
    built = _undirected_same_thread(same_thread, ev_gold)

    rows = []
    for t, dmap in sorted(threads.items()):
        vids = [dmap[d] for d in sorted(dmap) if dmap[d] in ev_gold]
        comps_hit = {comp_of[v] for v in vids}
        depths = sorted(dmap)
        tot = linked = 0
        for i in range(len(depths) - 1):
            newer, older = dmap[depths[i]], dmap[depths[i + 1]]
            if newer not in ev_gold or older not in ev_gold:
                continue
            tot += 1
            if frozenset((older, newer)) in built:
                linked += 1
        rows.append({
            "thread": t,
            "events_present": len(vids),
            "n_components": len(comps_hit),
            "fragmented": len(comps_hit) > 1,
            "gold_pairs": tot,
            "pairs_linked": linked,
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
    print("B. THREAD ASSIGNMENT (SAME_THREAD connected components)")
    for k, v in r["B_thread_assignment"].items():
        if k not in ("component_size_hist", "entity_span"):
            line(k, v)
    print("C. THREAD-LINK STRUCTURE (untyped SAME_THREAD chain)")
    for k, v in r["C_thread_link_structure"].items():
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
            events, same_thread, entity_links = load_constructed(cur, args.graph)

    threads, gold_pairs = build_gold_threads(gold)
    extraction = analyze_extraction(gold, events, faults)
    thread_stats, comps = analyze_threads(gold, events, same_thread, entity_links, faults)
    link_structure = analyze_link_structure(gold, same_thread, gold_pairs, faults)
    boundary = analyze_boundary(gold, events, threads, comps, faults)
    ts_nonmono = _count_nonmonotonic(gold, threads)

    report = {
        "db": args.db, "collection": args.collection, "graph": args.graph,
        "A_extraction": extraction,
        "B_thread_assignment": thread_stats,
        "C_thread_link_structure": link_structure,
        "D_boundary_retrieval": boundary,
        "data_quality": {"threads_nonmonotonic_ts_vs_depth": ts_nonmono,
                         "n_threads": len(threads)},
        "fault_counts": {k: len(v) for k, v in faults.items()},
        "fault_example_cap": MAX_FAULT_EXAMPLES,
    }

    (out_dir / "kg_diag_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "kg_diag_faults.json").write_text(json.dumps({k: v for k, v in faults.items()}, indent=2))
    rows = per_thread_rows(gold, events, same_thread, threads, comps)
    with (out_dir / "kg_diag_per_thread.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    _print_summary(report)
    print(f"\nArtifacts written to {out_dir}/")
    print("  kg_diag_report.json  kg_diag_per_thread.csv  kg_diag_faults.json")


if __name__ == "__main__":
    main()
