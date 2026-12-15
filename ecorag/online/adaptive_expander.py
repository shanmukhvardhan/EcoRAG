"""Bounded requirement-conditioned cross-section evidence recovery."""

from ecorag.core.interfaces import (
    DocumentIndex,
    EmbeddingModel,
)

from ecorag.core.validation import (
    validate_embedding,
    validate_embedding_compatibility,
)

from ecorag.online.coverage_types import CoverageResult

from ecorag.online.coverage_assessor import (
    EvidenceCoverageAssessor,
)

from ecorag.online.retrieval_types import (
    RetrievalResult,
    RetrievedPassage,
)

from ecorag.online.expansion_types import (
    ExpansionConfig,
    ExpansionResult,
    ExpansionRound,
    StopReason,
)

from ecorag.online.branch_ranker import BranchRanker

from ecorag.online.evidence_merger import (
    merge_evidence,
    evidence_char_count,
)


class AdaptiveExpander:

    def __init__(
        self,
        index: DocumentIndex,
        embedding_model: EmbeddingModel,
        coverage_assessor: EvidenceCoverageAssessor,
        config: ExpansionConfig | None = None,
        *,
        gap_aware: bool = False,
    ) -> None:

        self.index = index

        self.embedding_model = embedding_model

        self.coverage_assessor = coverage_assessor

        self.config = config or ExpansionConfig()

        self.ranker = BranchRanker(index)
        self.gap_aware = gap_aware

    def _initial_candidates(
        self,
        retrieval: RetrievalResult,
    ) -> list[str]:

        candidates = list(
            retrieval.pruned_branch_ids
        )

        # Include unexplored children of depth-limited nodes.
        for node_id in retrieval.depth_limited_node_ids:

            children = self.index.get_children(
                node_id
            )

            candidates.extend(

                child.node_id

                for child in children
            )

        # Leaves excluded by the original result budget
        # can also contain missing evidence.
        candidates.extend(
            retrieval.result_limited_leaf_ids
        )

        return list(dict.fromkeys(candidates))

    def _search_branch(
        self,
        document_id: str,
        branch_id: str,
        branch_score: float,
        focused_embedding: list[float],
        remaining_evaluations: int,
    ) -> tuple[
        list[RetrievedPassage],
        list[str],
        int,
    ]:

        passages = []

        deferred = []

        evaluations = 0

        stack = [
            (branch_id, branch_score)
        ]

        visited = set()

        while stack:

            node_id, score = stack.pop()

            if node_id in visited:

                raise ValueError(
                    "Repeated node during branch traversal."
                )

            visited.add(node_id)

            node = self.index.get_node(node_id)

            if node.document_id != document_id:

                raise ValueError(
                    "Branch contains a foreign document node."
                )

            if node.is_leaf:

                for passage in self.index.get_passages_for_node(
                    node_id
                ):

                    if (
                        passage.document_id != document_id
                        or passage.node_id != node_id
                    ):

                        raise ValueError(
                            "Invalid recovered passage ownership."
                        )

                    passages.append(
                        RetrievedPassage(
                            passage=passage,
                            score=score,
                            node_id=node_id,
                        )
                    )

                continue

            children = self.index.get_children(
                node_id
            )

            child_ids = [
                child.node_id
                for child in children
            ]

            if (
                len(child_ids) != len(node.children_ids)
                or set(child_ids) != set(node.children_ids)
            ):

                raise ValueError(
                    "Inconsistent branch children."
                )

            for child in children:

                if (
                    child.parent_id != node_id
                    or child.depth != node.depth + 1
                    or child.document_id != document_id
                ):

                    raise ValueError(
                        "Invalid branch hierarchy."
                    )

            remaining = (
                remaining_evaluations
                - evaluations
            )

            if remaining <= 0:

                deferred.append(node_id)

                continue

            ranked, count = self.ranker.rank(

                document_id,

                focused_embedding,

                child_ids,

                remaining,
            )

            evaluations += count

            selected = ranked[
                :self.config.children_per_node
            ]

            selected_ids = {
                item.node_id
                for item in selected
            }

            deferred.extend(

                child_id

                for child_id in child_ids

                if child_id not in selected_ids
            )

            for child in reversed(selected):

                stack.append(
                    (
                        child.node_id,
                        child.score,
                    )
                )

        return passages, deferred, evaluations

    def expand(
        self,
        retrieval: RetrievalResult,
        coverage: CoverageResult,
    ) -> ExpansionResult:

        document_id = retrieval.document_id

        question = retrieval.query

        initial_passages = list(
            retrieval.passages
        )

        initial_ids = tuple(

            item.passage.passage_id

            for item in initial_passages
        )

        if set(initial_ids) != set(
            coverage.evidence_passage_ids
        ):

            raise ValueError(
                "Initial coverage does not match retrieved evidence."
            )

        if len(initial_ids) != len(set(initial_ids)):

            raise ValueError(
                "Initial retrieval contains duplicate evidence."
            )

        for item in initial_passages:

            if item.passage.document_id != document_id:

                raise ValueError(
                    "Initial evidence belongs to another document."
                )

        result = ExpansionResult(

            document_id=document_id,

            question=question,

            initial_coverage=coverage,

            final_coverage=coverage,

            passages=initial_passages,

            initial_passage_ids=initial_ids,

            stop_reason=StopReason.MAX_ROUNDS,
        )

        if coverage.all_supported:

            result.stop_reason = StopReason.ALL_SUPPORTED

            return result

        candidates = self._initial_candidates(
            retrieval
        )

        if not candidates:

            result.stop_reason = StopReason.NO_CANDIDATES

            return result

        if (
            evidence_char_count(result.passages)
            >= self.config.max_context_chars
        ):

            result.stop_reason = StopReason.CONTEXT_BUDGET

            return result

        index_config = self.index.get_embedding_config(
            document_id
        )

        validate_embedding_compatibility(

            index_config,

            self.embedding_model.config,
        )

        # Cache one vector per distinct focused query.
        query_cache: dict[str, list[float]] = {}

        # Branches already searched for the same requirement.
        attempted: set[tuple[str, str]] = set()

        for round_number in range(
            1,
            self.config.max_rounds + 1,
        ):

            round_info = ExpansionRound(

                round_number=round_number,

                coverage_before=(
                    result.final_coverage.estimated_coverage
                ),
            )

            result.rounds.append(round_info)

            context_blocked = False

            unresolved_requirements = (
    result.final_coverage.unresolved_requirements
)

            for requirement_position, requirement in enumerate(
    unresolved_requirements
):

                remaining_nodes = (

                    self.config.max_node_evaluations

                    - result.similarity_evaluations
                )

                remaining_passages = (

                    self.config.max_new_passages

                    - len(result.recovered_passage_ids)
                )

                if (
                    remaining_nodes <= 0
                    or remaining_passages <= 0
                ):

                    break

                eligible = [

                    node_id

                    for node_id in candidates

                    if (
                        requirement.requirement_id,
                        node_id,
                    ) not in attempted
                ]

                if not eligible:
                    continue

                round_info.targeted_requirement_ids.append(
                    requirement.requirement_id
                )

                focused_query = requirement.focused_query
                if self.gap_aware:
                    assessment = next(a for a in result.final_coverage.assessments
                                      if a.requirement_id == requirement.requirement_id)
                    focused_query = getattr(assessment, "recovery_query", "") or focused_query
                    round_info.focused_queries[requirement.requirement_id] = focused_query
                    # Prefer candidates with high already-computed original-query relevance
                    # if the remaining ranking budget cannot score the entire frontier.
                    original_scores = {nid: score for trace in retrieval.traces
                                       for nid, score in trace.candidate_scores.items()}
                    eligible.sort(key=lambda nid: -original_scores.get(nid, 0.0))

                if focused_query not in query_cache:

                    embedding = (
                        self.embedding_model.embed_query(
                            focused_query
                        )
                    )

                    validate_embedding(
                        embedding,
                        index_config,
                    )

                    query_cache[focused_query] = list(
                        embedding
                    )

                    result.embedding_calls += 1

                focused_embedding = query_cache[
                    focused_query
                ]

                requirements_remaining = (
    len(unresolved_requirements)
    - requirement_position
)

                requirement_budget = max(
    1,
    remaining_nodes // requirements_remaining,
)

                ranking_budget = min(
    len(eligible),
    max(
        1,
        (requirement_budget * 2) // 3,
    ),
)

                requirement_start = (
    result.similarity_evaluations
)

                ranked, evaluations = self.ranker.rank(

                    document_id,

                    focused_embedding,

                    eligible,

                    ranking_budget,
                )

                result.similarity_evaluations += evaluations

                round_info.similarity_evaluations += evaluations

                round_info.ranked_branches[
                    requirement.requirement_id
                ] = ranked

                selected = [

                    item

                    for item in ranked

                    if item.score >= self.config.min_branch_score

                ][:self.config.branches_per_requirement]

                for branch in selected:

                    if (
                        len(result.recovered_passage_ids)
                        >= self.config.max_new_passages
                    ):

                        break

                    attempted.add(
                        (
                            requirement.requirement_id,
                            branch.node_id,
                        )
                    )

                    round_info.explored_branch_ids.append(
                        branch.node_id
                    )

                    remaining_nodes = (

                        self.config.max_node_evaluations

                        - result.similarity_evaluations
                    )
                    remaining_nodes = min(
    self.config.max_node_evaluations
    - result.similarity_evaluations,

    requirement_budget
    - (
        result.similarity_evaluations
        - requirement_start
    ),
)

                    remaining_nodes = max(
    0,
    remaining_nodes,
)
                    recovered, deferred, evaluations = (
                        self._search_branch(

                            document_id,

                            branch.node_id,

                            branch.score,

                            focused_embedding,

                            remaining_nodes,
                        )
                    )

                    result.similarity_evaluations += (
                        evaluations
                    )

                    round_info.similarity_evaluations += (
                        evaluations
                    )

                    candidates = list(dict.fromkeys(candidates + deferred))
                    if self.gap_aware and branch.node_id in deferred:
                        # A budget-limited internal branch is not fully searched.
                        attempted.discard((requirement.requirement_id, branch.node_id))

                    remaining_passages = (

                        self.config.max_new_passages

                        - len(result.recovered_passage_ids)
                    )

                    merged = merge_evidence(

                        existing=result.passages,

                        candidates=recovered,

                        max_new_passages=remaining_passages,

                        max_context_chars=(
                            self.config.max_context_chars
                        ),
                    )

                    result.passages = merged.passages

                    result.recovered_passage_ids.extend(
                        merged.added_passage_ids
                    )

                    round_info.new_passage_ids.extend(
                        merged.added_passage_ids
                    )

                    if merged.rejected_by_budget:

                        context_blocked = True

            # Reassess only if evidence actually changed.
            if round_info.new_passage_ids:

                result.final_coverage = (
                    self.coverage_assessor.assess(

                        question,

                        coverage.requirements,

                        [
                            item.passage
                            for item in result.passages
                        ],
                    )
                )

                result.coverage_llm_calls += (
                    result.final_coverage.attempts
                )

            round_info.coverage_after = (
                result.final_coverage.estimated_coverage
            )

            if result.final_coverage.all_supported:

                result.stop_reason = (
                    StopReason.ALL_SUPPORTED
                )

                return result

            if (
                result.similarity_evaluations
                >= self.config.max_node_evaluations
            ):

                result.stop_reason = StopReason.NODE_BUDGET

                return result

            if (
                len(result.recovered_passage_ids)
                >= self.config.max_new_passages
            ):

                result.stop_reason = (
                    StopReason.PASSAGE_BUDGET
                )

                return result

            if not round_info.new_passage_ids:
                # In the experimental mode, a dead end does not prove that the
                # remaining frontier has no evidence. Continue only within the
                # existing round/node/passage/character budgets.
                can_continue = (
                    self.gap_aware and not context_blocked
                    and round_number < self.config.max_rounds
                    and round_info.similarity_evaluations > 0
                    and any((r.requirement_id, nid) not in attempted
                            for r in result.final_coverage.unresolved_requirements
                            for nid in candidates)
                )
                if can_continue:
                    continue
                result.stop_reason = (StopReason.CONTEXT_BUDGET if context_blocked
                                      else StopReason.NO_PROGRESS)
                return result

            remaining_candidates = any(

                (
                    requirement.requirement_id,
                    node_id,
                ) not in attempted

                for requirement in (
                    result.final_coverage.unresolved_requirements
                )

                for node_id in candidates
            )

            if not remaining_candidates:

                result.stop_reason = (
                    StopReason.NO_CANDIDATES
                )

                return result

        return result
