from __future__ import annotations

from .contracts import GraphMapper
from .models import EvidenceRecord, GraphEdge, GraphNode
from .parsers import BaseDatasetParser


class DatasetParserMapper(GraphMapper):
    """Maps evidence records via a dataset-specific parser into a unified graph schema."""

    def __init__(self, parser: BaseDatasetParser) -> None:
        self.parser = parser

    def map_evidence(self, evidence: list[EvidenceRecord]) -> tuple[list[GraphNode], list[GraphEdge]]:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []

        for item in evidence:
            parsed_nodes, parsed_edges = self.parser.parse_record(item)
            nodes.extend(parsed_nodes)
            edges.extend(parsed_edges)

        return nodes, edges
