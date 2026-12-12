
"""Configuration and result objects for hierarchical retrieval."""

from dataclasses import dataclass, field

from ecorag.core.schemas import Node, Passage

from ecorag.online.adaptive_threshold import ThresholdConfig


@dataclass(frozen=True)
class RetrievalConfig:

    threshold: ThresholdConfig = field(
        default_factory=ThresholdConfig
    )

    max_depth: int = 5
    max_results: int = 15

    cap_leaf_results: bool = False

    def __post_init__(self) -> None:

        if type(self.max_depth) is not int:
            raise ValueError("max_depth must be an integer.")

        if type(self.max_results) is not int:
            raise ValueError("max_results must be an integer.")

        if self.max_depth < 0:
            raise ValueError("max_depth cannot be negative.")

        if self.max_results < 1:
            raise ValueError("max_results must be positive.")


@dataclass(frozen=True)
class ScoredNode:

    node: Node
    score: float


@dataclass(frozen=True)
class RetrievedPassage:

    passage: Passage
    score: float
    node_id: str


@dataclass
class SelectionTrace:

    parent_id: str
    depth: int

    threshold: float

    candidate_scores: dict[str, float]

    selected_ids: list[str]
    pruned_ids: list[str]


@dataclass
class RetrievalResult:

    document_id: str
    query: str

    query_embedding: list[float]

    matched_nodes: list[ScoredNode] = field(
        default_factory=list
    )

    leaf_matches: list[ScoredNode] = field(
        default_factory=list
    )

    fallback_nodes: list[ScoredNode] = field(
        default_factory=list
    )

    passages: list[RetrievedPassage] = field(
        default_factory=list
    )

    selected_node_ids: list[str] = field(
        default_factory=list
    )

    pruned_branch_ids: list[str] = field(
        default_factory=list
    )

    depth_limited_node_ids: list[str] = field(
        default_factory=list
    )

    result_limited_leaf_ids: list[str] = field(
        default_factory=list
    )

    traces: list[SelectionTrace] = field(
        default_factory=list
    )

    similarity_evaluations: int = 0
