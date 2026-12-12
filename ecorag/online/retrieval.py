
"""Hierarchical recursive retrieval for EcoRAG.

Traversal concept adapted from HiSem-RAG:
https://github.com/CharmingDaiDai/HiSem-RAG

Reference revision:
d25bbed5b64a380213bef3479d2c2f75fb7e494a

Upstream license: CC BY-NC-SA 4.0.

EcoRAG additions include shared index interfaces,
original evidence retrieval, branch-selection traces,
and explicit recording of unexplored branches.
"""

from ecorag.core.interfaces import (
    DocumentIndex,
    EmbeddingModel,
)

from ecorag.core.schemas import Node

from ecorag.core.validation import (
    validate_embedding,
    validate_embedding_compatibility,
)

from ecorag.online.similarity import cosine_similarity

from ecorag.online.adaptive_threshold import (
    select_candidates,
)

from ecorag.online.retrieval_types import (
    RetrievalConfig,
    RetrievalResult,
    RetrievedPassage,
    ScoredNode,
    SelectionTrace,
)


class HierarchicalRetriever:
    """Retrieve relevant original evidence from a document tree."""

    def __init__(
        self,
        index: DocumentIndex,
        embedding_model: EmbeddingModel,
        config: RetrievalConfig | None = None,
    ) -> None:

        self.index = index
        self.embedding_model = embedding_model
        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        document_id: str,
        query: str,
    ) -> RetrievalResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        document = self.index.get_document(document_id)

        embedding_config = self.index.get_embedding_config(
            document_id
        )

        validate_embedding_compatibility(
            embedding_config,
            self.embedding_model.config,
        )

        query_embedding = self.embedding_model.embed_query(
            query
        )

        validate_embedding(
            query_embedding,
            embedding_config,
        )

        result = RetrievalResult(
            document_id=document.document_id,
            query=query,
            query_embedding=list(query_embedding),
        )

        root = self.index.get_root(document_id)

        if root.document_id != document_id:
            raise ValueError("Root belongs to another document.")

        root_score = self._score_node(
            root,
            query_embedding,
            result,
        )

        self._traverse(
            root,
            root_score,
            result,
        )

        result.matched_nodes.sort(
            key=lambda match: match.score,
            reverse=True,
        )

        result.leaf_matches.sort(
            key=lambda match: match.score,
            reverse=True,
        )

        if self.config.cap_leaf_results:

            excluded = result.leaf_matches[
                self.config.max_results:
            ]

            result.result_limited_leaf_ids = [
                match.node.node_id
                for match in excluded
            ]

            result.leaf_matches = result.leaf_matches[
                :self.config.max_results
            ]

        if not result.leaf_matches:

            result.fallback_nodes = [
                match
                for match in result.matched_nodes
                if not match.node.is_leaf
            ][:self.config.max_results]

        self._collect_passages(result)

        return result

    def _score_node(
        self,
        node: Node,
        query_embedding: list[float],
        result: RetrievalResult,
    ) -> float:

        embedding = self.index.get_embedding(node.node_id)

        score = cosine_similarity(
            query_embedding,
            embedding,
        )

        result.similarity_evaluations += 1

        return score

    def _traverse(
        self,
        node: Node,
        score: float,
        result: RetrievalResult,
    ) -> None:

        result.matched_nodes.append(
            ScoredNode(
                node=node,
                score=score,
            )
        )

        result.selected_node_ids.append(node.node_id)

        if node.is_leaf:

            result.leaf_matches.append(
                ScoredNode(
                    node=node,
                    score=score,
                )
            )

            return

        if node.depth >= self.config.max_depth:

            result.depth_limited_node_ids.append(
                node.node_id
            )

            return

        children = self.index.get_children(node.node_id)

        child_ids = [
            child.node_id
            for child in children
        ]

        if (
            len(child_ids) != len(node.children_ids)
            or set(child_ids) != set(node.children_ids)
        ):
            raise ValueError(
                f"Inconsistent children for node {node.node_id}"
            )

        for child in children:

            if (
                child.document_id != result.document_id
                or child.parent_id != node.node_id
                or child.depth != node.depth + 1
            ):
                raise ValueError(
                    f"Invalid hierarchy at node {child.node_id}"
                )

        child_scores = [
            self._score_node(
                child,
                result.query_embedding,
                result,
            )
            for child in children
        ]

        selection = select_candidates(
            child_scores,
            self.config.threshold,
        )

        selected_ids = [
            children[index].node_id
            for index in selection.selected_indices
        ]

        pruned_ids = [
            children[index].node_id
            for index in selection.pruned_indices
        ]

        result.traces.append(
            SelectionTrace(
                parent_id=node.node_id,
                depth=node.depth,
                threshold=selection.threshold,
                candidate_scores=dict(
                    zip(child_ids, child_scores)
                ),
                selected_ids=selected_ids,
                pruned_ids=pruned_ids,
            )
        )

        result.pruned_branch_ids.extend(pruned_ids)

        for index in selection.selected_indices:

            self._traverse(
                children[index],
                child_scores[index],
                result,
            )

    def _collect_passages(
        self,
        result: RetrievalResult,
    ) -> None:

        seen_passages: set[str] = set()

        for match in result.leaf_matches:

            node = match.node

            passages = self.index.get_passages_for_node(
                node.node_id
            )

            for passage in passages:

                if (
                    passage.document_id != result.document_id
                    or passage.node_id != node.node_id
                ):
                    raise ValueError(
                        "Invalid retrieved passage ownership."
                    )

                if passage.passage_id in seen_passages:
                    continue

                seen_passages.add(passage.passage_id)

                result.passages.append(
                    RetrievedPassage(
                        passage=passage,
                        score=match.score,
                        node_id=node.node_id,
                    )
                )
