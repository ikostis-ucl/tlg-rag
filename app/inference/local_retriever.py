"""Local retrieval mode: graph-anchored + temporally-filtered + semantic re-ranking."""
from __future__ import annotations

import calendar
import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from dateutil import parser as dateutil_parser
from tqdm.auto import tqdm

from app.faiss_compat import faiss, l2_normalize
from ._base_retriever import _BaseRetriever
from .age_query_engine import AgeQueryEngine
from .models import QueryEntityExtractionResult
from .retriever_utils import format_id_array


@dataclass
class _CandidateEvent:
    event_id: str
    evidence_id: str
    text: str
    source_evidence_id: str | None
    iso_datetime: str | None


def _parse_query_timepoint_iso(tp_str: str, bound: str) -> str | None:
    tp_str = tp_str.strip()

    if re.fullmatch(r"\d{4}", tp_str):
        year = int(tp_str)
        return f"{year}-12-31" if bound == "before" else f"{year}-01-01"

    ym = re.fullmatch(r"(\d{4})[-/](\d{1,2})", tp_str)
    if ym:
        year, month = int(ym.group(1)), int(ym.group(2))
        if bound == "before":
            last_day = calendar.monthrange(year, month)[1]
            return f"{year}-{month:02d}-{last_day:02d}"
        return f"{year}-{month:02d}-01"

    try:
        dt = dateutil_parser.parse(tp_str, default=datetime(1970, 1, 1))
        has_day = re.search(r"\b\d{1,2}\b", tp_str) or re.search(r"[-/]\d{2}", tp_str)
        if has_day:
            return dt.strftime("%Y-%m-%dT%H:%M:%S") if (dt.hour or dt.minute or dt.second) else dt.strftime("%Y-%m-%d")

        year, month = dt.year, dt.month
        if bound == "before":
            last_day = calendar.monthrange(year, month)[1]
            return f"{year}-{month:02d}-{last_day:02d}"
        return f"{year}-{month:02d}-01"
    except Exception:
        return None


def _parse_timepoint_datetime(iso_value: str) -> datetime | None:
    """Best-effort parser for TIMEPOINT iso_datetime values.

    Returns a naive UTC datetime when timezone info exists, otherwise a naive
    datetime preserving the parsed local value.
    """
    try:
        dt = dateutil_parser.parse(iso_value)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except Exception:
        return None


def _timepoint_sort_key(entry: tuple[str, str, str]) -> tuple[bool, datetime, str]:
    _, iso, _ = entry
    dt = _parse_timepoint_datetime(iso)
    return dt is None, dt or datetime.max, iso


def _normalize_query_timepoint(value: object) -> tuple[str | None, str | None]:
    """Return (date_text, indicator) from legacy/string or structured TIMEPOINT input."""
    if isinstance(value, dict):
        raw_date = value.get("date")
        raw_indicator = value.get("indicator")
        date_text = raw_date.strip() if isinstance(raw_date, str) else ""
        indicator = raw_indicator.strip().lower() if isinstance(raw_indicator, str) else ""
        if not date_text:
            return None, None
        if indicator not in {"on", "before", "after"}:
            indicator = "on"
        return date_text, indicator

    if isinstance(value, str):
        date_text = value.strip()
        if date_text:
            return date_text, None

    return None, None


class LocalRetriever(_BaseRetriever):
    """Six-step local retrieval over graph data only (no vector table access)."""

    def __init__(
            self,
            connection_string: str,
            graph_name: str,
            collection_name: str,
            embedding_model: str,
            model_cache_dir: str,
            top_k: int = 10,
            groq_api_key: str | None = None,
            llm_model: str = "llama-3.3-70b-versatile",
            llm_seed: int = 42,
            sim_high: float = 0.95,
            sim_low: float = 0.80,
            debug: bool = False,
            mu: float = 0.4,
            time_decay_sigma_days: float = 365.0,
            abl_no_boundary_selection: bool = False,
            abl_no_anchor_judge: bool = False,
    ) -> None:
        super().__init__(
            connection_string=connection_string,
            graph_name=graph_name,
            collection_name=collection_name,
            embedding_model=embedding_model,
            model_cache_dir=model_cache_dir,
            top_k=top_k,
            groq_api_key=groq_api_key,
            llm_model=llm_model,
            llm_seed=llm_seed,
            sim_high=sim_high,
            sim_low=sim_low,
        )
        self._debug_enabled = debug
        # Paper Eq. 1 temporal weight mu; semantic weight is (1 - mu). Clamped to [0, 1].
        self.mu = min(1.0, max(0.0, mu))
        self.time_decay_sigma_days = time_decay_sigma_days if time_decay_sigma_days > 0 else 365.0
        # Ablation switches (already gated by ablation_mode upstream).
        self._abl_no_boundary_selection = abl_no_boundary_selection
        self._ablation_disable_anchor_judge = abl_no_anchor_judge

    @staticmethod
    def _sample_ids(values: list[str], *, max_items: int = 5) -> str:
        if not values:
            return "[]"
        clipped = values[:max_items]
        suffix = "" if len(values) <= max_items else f", ... (+{len(values) - max_items})"
        return "[" + ", ".join(clipped) + suffix + "]"

    def _debug_no_results(self, reason: str, **context: object) -> None:
        if not getattr(self, "_debug_enabled", False):
            return
        parts = [f"reason={reason}"]
        for key, value in context.items():
            parts.append(f"{key}={value}")
        tqdm.write("[INF-DEBUG][LOCAL] No passages retrieved: " + "; ".join(parts))

    def _debug_fallback_used(self, score: float, event_text: str) -> None:
        if not getattr(self, "_debug_enabled", False):
            return
        preview = (event_text[:50] + "...") if len(event_text) > 50 else event_text
        tqdm.write(f"[INF-DEBUG][LOCAL] Fallback semantic retrieval used: score={score:.3f} text={preview}")

    def retrieve(
            self,
            extraction: QueryEntityExtractionResult,
            finalized_query: str,
    ) -> list[str]:
        self._begin_embedding_query()
        try:
            actor_ids = self._find_anchor_ids("ACTOR", extraction.actors)
            detail_ids = self._find_anchor_ids("DETAIL", extraction.details)
            primary_timepoint = extraction.timepoints[0] if extraction.timepoints else None
            query_tp, tp_indicator = _normalize_query_timepoint(primary_timepoint)

            bound = extraction.timepoint_bound
            if bound not in {"before", "after", "none"}:
                bound = "none"
            if bound == "none" and tp_indicator in {"before", "after"}:
                # Keep local mode directional when indicator already provides a clear bound.
                bound = tp_indicator

            if not actor_ids and not detail_ids:
                # Attempt fallback: semantic search over all events in temporal range.
                if query_tp:
                    fallback_results = self._fallback_semantic_retrieval(
                        query_tp,
                        bound,
                        extraction.original_user_query,
                    )
                    if fallback_results:
                        return fallback_results

                self._debug_no_results(
                    "no_anchor_entities_resolved",
                    requested_actors=len(extraction.actors),
                    requested_details=len(extraction.details),
                )
                return []

            anchor_dt: datetime | None = None
            on_cutoff_dt: datetime | None = None
            fetch_dates = False
            if query_tp and bound in {"before", "after"}:
                canonical_tp = _parse_query_timepoint_iso(query_tp, bound)
                anchor_dt = _parse_timepoint_datetime(canonical_tp or query_tp)
            elif query_tp and bound == "none":
                # Undirected "on"/exact-date query (a genuine in-query date, not the
                # echoed feeder dateline). There is no directional graph filter here, so
                # anchor the ranking to the queried period and mask events dated after it
                # (TempRALM Eq. 5). Anchor at the period end so the score reflects the
                # as-of-query state; the mask keeps undated events (they fall back to the
                # semantic term alone) rather than dropping them.
                canonical_end = _parse_query_timepoint_iso(query_tp, "before")
                anchor_dt = _parse_timepoint_datetime(canonical_end or query_tp)
                on_cutoff_dt = anchor_dt
                if on_cutoff_dt is not None and (
                        on_cutoff_dt.hour, on_cutoff_dt.minute, on_cutoff_dt.second
                ) == (0, 0, 0):
                    on_cutoff_dt = on_cutoff_dt.replace(
                        hour=23, minute=59, second=59, microsecond=999999
                    )
                fetch_dates = True

            if query_tp and bound in {"before", "after"}:
                timepoints = self._collect_timepoints(actor_ids, detail_ids)
                tp_ids = self._filter_timepoints(timepoints, query_tp, bound)
                if not tp_ids:
                    self._debug_no_results(
                        "timepoint_filter_excluded_all",
                        query_timepoint=query_tp,
                        bound=bound,
                        anchor_ids=self._sample_ids(actor_ids + detail_ids),
                        candidate_timepoints=len(timepoints),
                    )
                    return []
            else:
                tp_ids = None

            candidates = self._get_candidate_events(
                actor_ids, detail_ids, tp_ids, fetch_dates=fetch_dates
            )
            if not candidates:
                self._debug_no_results(
                    "no_candidate_events",
                    actor_anchor_count=len(actor_ids),
                    detail_anchor_count=len(detail_ids),
                    filtered_timepoint_count=len(tp_ids or []),
                    time_filter_applied=tp_ids is not None,
                )
                return []

            if self._abl_no_boundary_selection:
                # Ablation: skip chain-boundary collapse, keep the full candidate pool.
                boundary_events = candidates
            else:
                boundary_events = self._resolve_chain_boundaries(candidates, bound=bound, anchor_dt=anchor_dt)
            if not boundary_events:
                self._debug_no_results(
                    "boundary_resolution_empty",
                    candidate_event_count=len(candidates),
                    bound=bound,
                    anchor_timepoint=query_tp or "<none>",
                )
                return []

            passages = self._rank_boundary_events(
                boundary_events, finalized_query, anchor_dt, future_cutoff_dt=on_cutoff_dt
            )
            if not passages:
                with_text = sum(1 for event in boundary_events if event.text)
                self._debug_no_results(
                    "no_boundary_text_for_semantic_rerank",
                    boundary_event_count=len(boundary_events),
                    boundary_event_with_text_count=with_text,
                )
            return passages
        finally:
            self._end_embedding_query()

    def _collect_timepoints(
            self,
            actor_ids: list[str],
            detail_ids: list[str],
    ) -> list[tuple[str, str, str]]:
        engine = self._engine()
        result: dict[str, tuple[str, str, str]] = {}
        proj = "tp_id agtype, iso_datetime agtype, granularity agtype"

        if actor_ids:
            arr = format_id_array(actor_ids)
            cypher = (
                f"MATCH (a:ACTOR)-[:IS_INVOLVED_IN]->(:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                f"WHERE a.id IN {arr} RETURN DISTINCT t.id, t.iso_datetime, t.granularity"
            )
            for row in engine.execute(cypher, proj):
                tp_id = AgeQueryEngine.parse_scalar(row[0])
                iso = AgeQueryEngine.parse_scalar(row[1])
                gran = AgeQueryEngine.parse_scalar(row[2])
                if isinstance(tp_id, str) and isinstance(iso, str):
                    result[tp_id] = (tp_id, iso, str(gran or "unknown"))

        if detail_ids:
            arr = format_id_array(detail_ids)
            cypher = (
                f"MATCH (d:DETAIL)-[:IS_DETAIL_OF]->(:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                f"WHERE d.id IN {arr} RETURN DISTINCT t.id, t.iso_datetime, t.granularity"
            )
            for row in engine.execute(cypher, proj):
                tp_id = AgeQueryEngine.parse_scalar(row[0])
                iso = AgeQueryEngine.parse_scalar(row[1])
                gran = AgeQueryEngine.parse_scalar(row[2])
                if isinstance(tp_id, str) and isinstance(iso, str):
                    result[tp_id] = (tp_id, iso, str(gran or "unknown"))

        return sorted(result.values(), key=_timepoint_sort_key)

    @staticmethod
    def _filter_timepoints(
            timepoints: list[tuple[str, str, str]],
            query_tp_str: str,
            bound: str,
    ) -> list[str]:
        tp_canonical = _parse_query_timepoint_iso(query_tp_str, bound)
        if tp_canonical is None:
            return [tp_id for tp_id, _, _ in timepoints]

        query_dt = _parse_timepoint_datetime(tp_canonical)

        filtered: list[str] = []
        for tp_id, iso, _ in timepoints:
            if bound == "none":
                filtered.append(tp_id)
                continue

            point_dt = _parse_timepoint_datetime(iso)
            if query_dt is not None and point_dt is not None:
                if bound == "before" and point_dt <= query_dt:
                    filtered.append(tp_id)
                elif bound == "after" and point_dt >= query_dt:
                    filtered.append(tp_id)
                continue

            # Fallback for unparsable values: compare canonical strings.
            if bound == "before" and iso <= tp_canonical:
                filtered.append(tp_id)
            elif bound == "after" and iso >= tp_canonical:
                filtered.append(tp_id)
        return filtered

    def _get_candidate_events(
            self,
            actor_ids: list[str],
            detail_ids: list[str],
            tp_ids: list[str] | None,
            fetch_dates: bool = False,
    ) -> list[_CandidateEvent]:
        engine = self._engine()
        result: dict[str, _CandidateEvent] = {}

        def _parse_row_with_tp(row: tuple) -> _CandidateEvent | None:
            event_id = AgeQueryEngine.parse_scalar(row[0])
            evidence_id = AgeQueryEngine.parse_scalar(row[1])
            text = AgeQueryEngine.parse_scalar(row[2])
            src_id = AgeQueryEngine.parse_scalar(row[3])
            iso = AgeQueryEngine.parse_scalar(row[4])
            if not isinstance(event_id, str):
                return None
            return _CandidateEvent(
                event_id=event_id,
                evidence_id=str(evidence_id or event_id),
                text=str(text or ""),
                source_evidence_id=str(src_id) if isinstance(src_id, str) else None,
                iso_datetime=str(iso) if isinstance(iso, str) else None,
            )

        def _parse_row_no_tp(row: tuple) -> _CandidateEvent | None:
            event_id = AgeQueryEngine.parse_scalar(row[0])
            evidence_id = AgeQueryEngine.parse_scalar(row[1])
            text = AgeQueryEngine.parse_scalar(row[2])
            src_id = AgeQueryEngine.parse_scalar(row[3])
            if not isinstance(event_id, str):
                return None
            return _CandidateEvent(
                event_id=event_id,
                evidence_id=str(evidence_id or event_id),
                text=str(text or ""),
                source_evidence_id=str(src_id) if isinstance(src_id, str) else None,
                iso_datetime=None,
            )

        proj5 = "eid agtype, evid agtype, txt agtype, srcid agtype, iso agtype"
        proj4 = "eid agtype, evid agtype, txt agtype, srcid agtype"

        if actor_ids:
            arr = format_id_array(actor_ids)
            if tp_ids is not None:
                tarr = format_id_array(tp_ids)
                cypher = (
                    f"MATCH (a:ACTOR)-[:IS_INVOLVED_IN]->(e:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                    f"WHERE a.id IN {arr} AND t.id IN {tarr} "
                    f"RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id, t.iso_datetime"
                )
                for row in engine.execute(cypher, proj5):
                    ev = _parse_row_with_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev
            elif fetch_dates:
                # "on"/exact-date path: keep every anchored event (OPTIONAL MATCH so
                # undated events survive) and carry its timepoint for temporal ranking.
                cypher = (
                    f"MATCH (a:ACTOR)-[:IS_INVOLVED_IN]->(e:EVENT) "
                    f"WHERE a.id IN {arr} "
                    f"OPTIONAL MATCH (e)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                    f"RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id, t.iso_datetime"
                )
                for row in engine.execute(cypher, proj5):
                    ev = _parse_row_with_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev
            else:
                cypher = (
                    f"MATCH (a:ACTOR)-[:IS_INVOLVED_IN]->(e:EVENT) "
                    f"WHERE a.id IN {arr} RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id"
                )
                for row in engine.execute(cypher, proj4):
                    ev = _parse_row_no_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev

        if detail_ids:
            arr = format_id_array(detail_ids)
            if tp_ids is not None:
                tarr = format_id_array(tp_ids)
                cypher = (
                    f"MATCH (d:DETAIL)-[:IS_DETAIL_OF]->(e:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                    f"WHERE d.id IN {arr} AND t.id IN {tarr} "
                    f"RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id, t.iso_datetime"
                )
                for row in engine.execute(cypher, proj5):
                    ev = _parse_row_with_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev
            elif fetch_dates:
                # "on"/exact-date path (see the ACTOR branch above).
                cypher = (
                    f"MATCH (d:DETAIL)-[:IS_DETAIL_OF]->(e:EVENT) "
                    f"WHERE d.id IN {arr} "
                    f"OPTIONAL MATCH (e)-[:OCCURRED_ON]->(t:TIMEPOINT) "
                    f"RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id, t.iso_datetime"
                )
                for row in engine.execute(cypher, proj5):
                    ev = _parse_row_with_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev
            else:
                cypher = (
                    f"MATCH (d:DETAIL)-[:IS_DETAIL_OF]->(e:EVENT) "
                    f"WHERE d.id IN {arr} RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id"
                )
                for row in engine.execute(cypher, proj4):
                    ev = _parse_row_no_tp(row)
                    if ev and ev.event_id not in result:
                        result[ev.event_id] = ev

        return list(result.values())

    def _resolve_chain_boundaries(
            self,
            events: list[_CandidateEvent],
            bound: str,
            anchor_dt: datetime | None,
    ) -> list[_CandidateEvent]:
        """Collapse each timeline thread to its as-of-query boundary event.

        TLG-RAG: threads are recovered as SAME_THREAD connected components and,
        within each thread, the single event closest to the query timestamp on the
        requested side is kept (most recent at-or-before for ``before``, earliest
        at-or-after for ``after``). No typed state-transition edges are consulted --
        the boundary is decided purely by TIMEPOINT proximity via
        ``_select_closest_event``. With no query timepoint (``bound == "none"``) the
        candidates are returned as-is for the semantic re-ranker to order.
        """
        if len(events) <= 1:
            return events
        if bound not in {"before", "after"}:
            return events

        event_by_id = {event.event_id: event for event in events}
        adjacency = self._fetch_same_thread_adjacency(list(event_by_id.keys()))
        components = self._connected_components(event_by_id.keys(), adjacency)

        selected: list[_CandidateEvent] = []
        for component in components:
            component_events = [event_by_id[event_id] for event_id in component if event_id in event_by_id]
            chosen = self._select_closest_event(component_events, bound=bound, anchor_dt=anchor_dt)
            if chosen is not None:
                selected.append(chosen)
        return selected

    def _fetch_same_thread_adjacency(self, event_ids: list[str]) -> dict[str, set[str]]:
        """Undirected SAME_THREAD adjacency restricted to the candidate events."""
        adjacency: dict[str, set[str]] = {event_id: set() for event_id in event_ids}
        if not event_ids:
            return adjacency

        arr = format_id_array(event_ids)
        rows = self._engine().execute(
            (
                f"MATCH (e1:EVENT)-[:SAME_THREAD]->(e2:EVENT) "
                f"WHERE e1.id IN {arr} AND e2.id IN {arr} "
                "RETURN e1.id, e2.id"
            ),
            "id1 agtype, id2 agtype",
        )
        for row in rows:
            left_id = AgeQueryEngine.parse_scalar(row[0])
            right_id = AgeQueryEngine.parse_scalar(row[1])
            if not isinstance(left_id, str) or not isinstance(right_id, str):
                continue
            if left_id == right_id:
                continue
            if left_id in adjacency and right_id in adjacency:
                adjacency[left_id].add(right_id)
                adjacency[right_id].add(left_id)
        return adjacency

    @staticmethod
    def _connected_components(event_ids: Iterable[str], adjacency: dict[str, set[str]]) -> list[set[str]]:
        members = set(event_ids)
        if not members:
            return []

        components: list[set[str]] = []
        seen: set[str] = set()
        for start in members:
            if start in seen:
                continue
            queue: deque[str] = deque([start])
            seen.add(start)
            component: set[str] = set()
            while queue:
                node = queue.popleft()
                component.add(node)
                for nxt in adjacency.get(node, set()):
                    if nxt in members and nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            components.append(component)
        return components

    @staticmethod
    def _select_closest_event(
            events: list[_CandidateEvent],
            *,
            bound: str,
            anchor_dt: datetime | None,
    ) -> _CandidateEvent | None:
        if not events:
            return None

        parsed: list[tuple[_CandidateEvent, datetime]] = []
        for event in events:
            if not event.iso_datetime:
                continue
            dt = _parse_timepoint_datetime(event.iso_datetime)
            if dt is not None:
                parsed.append((event, dt))

        if parsed:
            if anchor_dt is not None and bound == "before":
                side = [(event, dt) for event, dt in parsed if dt <= anchor_dt]
                pool = side if side else parsed
                chosen_event, _ = max(pool, key=lambda item: (item[1], item[0].event_id))
                return chosen_event
            if anchor_dt is not None and bound == "after":
                side = [(event, dt) for event, dt in parsed if dt >= anchor_dt]
                pool = side if side else parsed
                chosen_event, _ = min(pool, key=lambda item: (item[1], item[0].event_id))
                return chosen_event

            if bound == "before":
                chosen_event, _ = max(parsed, key=lambda item: (item[1], item[0].event_id))
                return chosen_event
            if bound == "after":
                chosen_event, _ = min(parsed, key=lambda item: (item[1], item[0].event_id))
                return chosen_event

        # Fallback for unparsable timestamps: stable deterministic event-id order.
        return sorted(events, key=lambda event: event.event_id)[0]

    def _semantic_retrieval(self, events: list[_CandidateEvent], finalized_query: str) -> list[str]:
        texts = list(dict.fromkeys(event.text for event in events if event.text))

        if not texts:
            return []

        query_vec = self._encode_texts([finalized_query])
        doc_vecs = self._encode_texts(texts)

        query_vec = l2_normalize(query_vec)
        doc_vecs = l2_normalize(doc_vecs)
        k = min(self.top_k, len(texts))
        index = faiss.IndexFlatIP(doc_vecs.shape[1])
        index.add(doc_vecs)
        _, indices = index.search(query_vec, k)
        return [texts[int(idx)] for idx in indices[0] if int(idx) >= 0]

    def _rank_boundary_events(
            self,
            events: list[_CandidateEvent],
            finalized_query: str,
            anchor_dt: datetime | None,
            future_cutoff_dt: datetime | None = None,
    ) -> list[str]:
        """Rank boundary events by the paper Eq. 1 score and return the top-k texts.

        s_rank(e, q) = (1 - mu) * cos(q, e) + mu * exp(-|dt(e) - tau| / sigma).
        When no query timepoint is available (anchor_dt is None), ranking uses the
        semantic term alone. When ``future_cutoff_dt`` is set (the undirected
        "on"/exact-date path), events dated strictly after it are masked out
        (TempRALM Eq. 5); the before/after paths are already graph-filtered and pass
        ``future_cutoff_dt=None`` so nothing is masked there.
        """
        first_event_by_text: dict[str, _CandidateEvent] = {}
        for event in events:
            if event.text and event.text not in first_event_by_text:
                first_event_by_text[event.text] = event
        texts = list(first_event_by_text.keys())
        if not texts:
            return []

        query_vec = l2_normalize(self._encode_texts([finalized_query]))
        doc_vecs = l2_normalize(self._encode_texts(texts))
        semantic_scores = doc_vecs @ query_vec[0]

        scored: list[tuple[str, float]] = []
        for idx, text in enumerate(texts):
            s_sem = float(semantic_scores[idx])
            event = first_event_by_text[text]
            event_dt = (
                _parse_timepoint_datetime(event.iso_datetime) if event.iso_datetime else None
            )
            # TempRALM Eq. 5 future mask (only on the "on"/exact-date path).
            if (
                    future_cutoff_dt is not None
                    and event_dt is not None
                    and event_dt > future_cutoff_dt
            ):
                continue
            if anchor_dt is None:
                combined = s_sem
            else:
                s_time = 0.0
                if event_dt is not None:
                    days_diff = abs((event_dt - anchor_dt).days)
                    s_time = float(np.exp(-days_diff / self.time_decay_sigma_days))
                combined = (1.0 - self.mu) * s_sem + self.mu * s_time
            scored.append((text, combined))

        scored.sort(key=lambda item: item[1], reverse=True)
        k = min(self.top_k, len(scored))
        return [text for text, _ in scored[:k]]

    def _rank_events_with_weighted_score(
            self,
            *,
            events: list[_CandidateEvent],
            query_text: str,
            anchor_dt: datetime | None,
    ) -> list[tuple[_CandidateEvent, float]]:
        """Rank EVENT candidates by semantic relevance and temporal proximity.

        Semantic scores come from FAISS over stored EVENT embeddings.
        Temporal score is exponentially decayed by day distance from anchor_dt.
        """
        eligible_events = [event for event in events if event.text.strip()]
        if not eligible_events:
            return []

        vectors_by_id = self._fetch_node_embeddings(
            node_ids=[event.event_id for event in eligible_events],
            label="EVENT",
        )
        scored_events = [event for event in eligible_events if event.event_id in vectors_by_id]
        if not scored_events:
            return []

        doc_vecs = np.vstack([vectors_by_id[event.event_id] for event in scored_events]).astype(np.float32)
        doc_vecs = l2_normalize(doc_vecs)

        query_vec = self._encode_texts([query_text])
        query_vec = l2_normalize(query_vec)
        index = faiss.IndexFlatIP(doc_vecs.shape[1])
        index.add(doc_vecs)
        semantic_scores_raw, semantic_indices = index.search(query_vec, len(scored_events))
        semantic_scores_by_idx: dict[int, float] = {
            int(doc_idx): float(semantic_scores_raw[0, rank_idx])
            for rank_idx, doc_idx in enumerate(semantic_indices[0])
            if int(doc_idx) >= 0
        }

        ranked: list[tuple[_CandidateEvent, float]] = []
        for idx, event in enumerate(scored_events):
            semantic_score = semantic_scores_by_idx.get(idx)
            if semantic_score is None:
                continue

            if anchor_dt is None:
                combined_score = semantic_score
            else:
                event_dt = _parse_timepoint_datetime(event.iso_datetime or "")
                if event_dt is None:
                    temporal_score = 0.0
                else:
                    days_diff = abs((event_dt - anchor_dt).days)
                    temporal_score = float(np.exp(-days_diff / self.time_decay_sigma_days))
                combined_score = (1.0 - self.mu) * semantic_score + self.mu * temporal_score

            ranked.append((event, combined_score))

        ranked.sort(key=lambda item: (item[1], item[0].event_id), reverse=True)
        return ranked

    def _fallback_semantic_retrieval(
            self,
            query_tp_str: str,
            bound: str,
            user_query: str,
    ) -> list[str]:
        """Fallback retrieval when no anchor entities are resolved.

        Retrieves EVENT nodes within temporal range, scores by semantic similarity
        + temporal proximity (exponentially penalized), and returns top-1 event.
        """
        # Parse query timepoint to establish temporal anchor.
        canonical_tp = _parse_query_timepoint_iso(query_tp_str, bound)
        anchor_dt = _parse_timepoint_datetime(canonical_tp or query_tp_str) if canonical_tp or query_tp_str else None

        if not anchor_dt:
            return []

        # Fetch all events with timepoints (no anchor filter).
        all_events = self._get_all_events_with_timepoints()
        if not all_events:
            return []

        # Filter by temporal bound. For 'none' with a single explicit timepoint,
        # treat it as an exact-day window [00:00:00, 23:59:59.999999].
        day_lower = anchor_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        day_upper = anchor_dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        filtered_events = []
        for event in all_events:
            if not event.iso_datetime:
                continue
            event_dt = _parse_timepoint_datetime(event.iso_datetime)
            if event_dt is None:
                continue

            if bound == "before" and event_dt <= anchor_dt:
                filtered_events.append(event)
            elif bound == "after" and event_dt >= anchor_dt:
                filtered_events.append(event)
            elif bound == "none" and day_lower <= event_dt <= day_upper:
                filtered_events.append(event)

        if not filtered_events:
            return []

        ranked = self._rank_events_with_weighted_score(
            events=filtered_events,
            query_text=user_query,
            anchor_dt=anchor_dt,
        )
        if not ranked:
            return []

        # Consider up to local_top_k, but return exactly one best passage.
        top_k_count = min(self.top_k, len(ranked))
        top_candidates = ranked[:top_k_count]
        best_event, best_score = top_candidates[0]
        self._debug_fallback_used(best_score, best_event.text)
        return [best_event.text]


    def _get_all_events_with_timepoints(self) -> list[_CandidateEvent]:
        """Fetch all EVENT nodes with timepoints (no anchor filtering)."""
        engine = self._engine()
        result: list[_CandidateEvent] = []

        proj = "eid agtype, evid agtype, txt agtype, srcid agtype, iso agtype"
        cypher = (
            "MATCH (e:EVENT)-[:OCCURRED_ON]->(t:TIMEPOINT) "
            "RETURN DISTINCT e.id, e.evidence_id, e.text, e.source_evidence_id, t.iso_datetime"
        )

        for row in engine.execute(cypher, proj):
            event_id = AgeQueryEngine.parse_scalar(row[0])
            evidence_id = AgeQueryEngine.parse_scalar(row[1])
            text = AgeQueryEngine.parse_scalar(row[2])
            src_id = AgeQueryEngine.parse_scalar(row[3])
            iso = AgeQueryEngine.parse_scalar(row[4])

            if not isinstance(event_id, str):
                continue

            result.append(_CandidateEvent(
                event_id=event_id,
                evidence_id=str(evidence_id or event_id),
                text=str(text or ""),
                source_evidence_id=str(src_id) if isinstance(src_id, str) else None,
                iso_datetime=str(iso) if isinstance(iso, str) else None,
            ))

        return result
