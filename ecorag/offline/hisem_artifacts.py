"""Section-level QASPER artifact reconstruction for HiSem-RAG.

Artifact contract reference: CharmingDaiDai/HiSem-RAG, MyNode.py,
revision d25bbed5b64a380213bef3479d2c2f75fb7e494a (CC BY-NC-SA 4.0).
This is a separate reconstruction, not the authors' offline implementation.
Do not feed these artifacts to the existing EcoRAG index loader.
"""
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class HiSemArtifact:
    document_id: str
    content_hash: str
    nodes: dict
    source_map: dict
    llm_calls: int
    retries: int


def _format_summary(summary, points):
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Empty semantic summary")
    return "Knowledge points: " + "; ".join(points) + "\n\nSummary: " + summary.strip()


def build_hisem_artifact(adapted, enricher=None):
    """Collapse paragraph leaves into their owning sections.

    With no enricher, return a structural diagnostic only. With a
    SemanticEnricher, reuse its bounded local/parent generation methods.
    Its private methods are an explicit dependency of this isolated adapter.
    Source offsets are relative to page_content, not the original PDF.
    """
    doc = adapted.document
    by_id = {n.node_id: n for n in adapted.hierarchy.nodes}
    if len(by_id) != len(adapted.hierarchy.nodes):
        raise ValueError("Duplicate input node ID")
    unit_to_leaf = adapted.hierarchy.block_to_leaf
    retained = {nid: n for nid, n in by_id.items()
                if n.node_type.value != "content_chunk"}
    root = retained[doc.root_id]
    owned = {nid: [] for nid in retained}
    seen = set()
    for unit in adapted.source_units:
        uid = unit.source_unit_id
        if uid in seen:
            raise ValueError("Duplicate source unit: " + uid)
        seen.add(uid)
        if not unit.original_text.strip():
            continue
        leaf = by_id[unit_to_leaf[uid]]
        if leaf.children_ids or leaf.parent_id not in retained:
            raise ValueError("Unexpected paragraph ownership: " + uid)
        if leaf.metadata.get("source_unit_id") != uid:
            raise ValueError("Source-unit mapping mismatch: " + uid)
        owned[leaf.parent_id].append(unit)
    if owned[root.node_id]:
        raise ValueError("Unexpected direct root content")
    nodes, mapping = {}, {}
    for nid, node in retained.items():
        child_ids = [c for c in node.children_ids if c in retained]
        prefix = "" if nid == root.node_id else " > ".join(node.title_path)
        content = prefix
        spans = []
        for unit in owned[nid]:
            content += "\n\n" if content else ""
            start = len(content)
            content += unit.original_text
            spans.append({"source_unit_id": unit.source_unit_id,
                          "content_char_start": start,
                          "content_char_end": len(content),
                          "source_char_start": 0,
                          "source_char_end": len(unit.original_text),
                          "kind": unit.kind})
        nodes[nid] = {"id": nid, "parent_id": node.parent_id,
                      "level": node.depth, "title": node.local_title,
                      "block_number": "", "knowledge_summary": "",
                      "page_content": content, "children": child_ids,
                      "embedding": [], "metadata": {"original_level": node.depth,
                          "section_path": list(node.title_path), "child_knowledge": []}}
        mapping[nid] = spans
    visited, active = set(), set()
    if enricher is not None:
        enricher._llm_call_count = 0
        enricher._retry_count = 0

    def visit(nid):
        if nid in visited or nid in active:
            raise ValueError("Invalid section tree: " + nid)
        active.add(nid)
        data, node = nodes[nid], retained[nid]
        children = data["children"]
        for cid in children:
            if nodes[cid]["parent_id"] != nid or nodes[cid]["level"] != data["level"] + 1:
                raise ValueError("Invalid section edge: " + cid)
            visit(cid)
        if not children and not mapping[nid]:
            raise ValueError("Empty section leaf: " + nid)
        if enricher is not None:
            local = ""
            if nid != root.node_id:
                # Heading path is structural context, not a paragraph evidence ID.
                evidence = [SimpleNamespace(original_text=u.original_text) for u in owned[nid]]
                if not evidence:
                    evidence = [SimpleNamespace(original_text=data["page_content"])]
                local = _format_summary(*enricher._enrich_leaf_bounded(node, evidence))
            child_records = [{"title": nodes[c]["title"],
                              "summary": nodes[c]["knowledge_summary"]} for c in children]
            data["metadata"]["child_knowledge"] = child_records
            combined = local
            if children:
                representations = [SimpleNamespace(local_title=r["title"],
                                    summary=r["summary"], key_points=[]) for r in child_records]
                aggregate = _format_summary(*enricher._aggregate_bounded(node, representations))
                combined = local + "\n\n[Child synthesis]\n" + aggregate if local else aggregate
            if not combined:
                raise ValueError("No summary for " + nid)
            data["knowledge_summary"] = combined
        active.remove(nid)
        visited.add(nid)
        if enricher is not None:
            print(f"HiSem sections enriched: {len(visited)}/{len(nodes)}", flush=True)
    visit(root.node_id)
    if visited != set(nodes):
        raise ValueError("Disconnected section tree")
    expected = {u.source_unit_id: u.original_text for u in adapted.source_units if u.original_text.strip()}
    actual = {}
    for nid, spans in mapping.items():
        for s in spans:
            uid = s["source_unit_id"]
            if uid in actual:
                raise ValueError("Duplicate exported source: " + uid)
            actual[uid] = nodes[nid]["page_content"][s["content_char_start"]:s["content_char_end"]]
    if actual != expected:
        raise ValueError("Source reconstruction mismatch")
    return HiSemArtifact(doc.document_id, doc.content_hash, nodes, mapping,
                         enricher._llm_call_count if enricher is not None else 0,
                         enricher._retry_count if enricher is not None else 0)
