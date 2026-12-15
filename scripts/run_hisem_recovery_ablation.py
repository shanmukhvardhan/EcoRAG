"""B18 pilot: frozen upstream HiSem retrieval + controlled recovery ablation.

Same raw-passage reranker, context budget and direct answer generator in all
arms. One recovery round, up to two previously unselected evidence-bearing
sections. Existing gap-aware assessor is advisory; no gold enters retrieval.
This is an isolated research adapter, not the final integrated EcoRAG pipeline.
"""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
import json

from scripts.run_hisem_qasper_retrieval import read, sha, write, REV, PARAMS, EMBED, EMBED_REV
from scripts.run_hisem_qasper_answers import restore_candidates, MODEL, MODEL_REV
from scripts.run_hisem_reference import direct_with_titles, score_units
from scripts.run_pilot_baselines import select_context, summarize
from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
from ecorag.offline.hisem_artifacts import build_hisem_artifact
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import retrieved_units, source_units
from ecorag.online.retrieval_types import RetrievedPassage
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextConfig
from ecorag.online.similarity import cosine_similarity
from ecorag.online.gap_aware_retrieval import OriginalQuestionDecomposer, GapAwareCoverageAssessor
from ecorag.online.requirement_types import DecompositionConfig
from ecorag.models.llm_client import OpenAICompatibleLLM
from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel

ARMS = ('rerank_only', 'unconditional_wider', 'targeted_recovery')
BRANCH_CAP = 2
CONFIG = ContextConfig(max_passages=6, max_context_chars=4000)


def ancestors(nid, tree):
    result = set()
    parent = tree[nid]['parent_id']
    while parent is not None:
        if parent in result:
            raise ValueError('Cycle in section hierarchy')
        result.add(parent)
        parent = tree[parent]['parent_id']
    return result


def frontier(tree, mapping, selected):
    """Exclude selected nodes and their ancestors/descendants.

    Returned sections own original evidence, but need not be leaves. This
    intentionally does not treat omitted passages *inside* a retrieved section
    as cross-section recovery, nor claim access to upstream pruning traces.
    """
    selected = set(selected)
    blocked = selected | set().union(*(ancestors(n, tree) for n in selected))
    return sorted(n for n in tree if mapping[n] and n not in blocked
                  and not (ancestors(n, tree) & selected))


def passage_groups(mapping, adapted):
    owner = {}
    for nid, spans in mapping.items():
        for s in spans:
            uid = s['source_unit_id']
            if uid in owner:
                raise ValueError('Duplicate source-unit ownership')
            owner[uid] = nid
    groups = {nid: [] for nid in mapping}
    for p in sorted(adapted.passages.passages, key=lambda p: p.order_index):
        ids = {s.source_unit_id for s in p.source_spans}
        if len(ids) != 1:
            raise ValueError('Unexpected multi-unit passage')
        nid = owner[next(iter(ids))]
        groups[nid].append(RetrievedPassage(passage=p, score=0.0, node_id=p.node_id))
    return groups


def pack(initial, groups, additional, scores):
    items = list(initial) + [p for nid in additional for p in groups[nid]]
    if len({p.passage.passage_id for p in items}) != len(items):
        raise ValueError('Duplicate candidate passage')
    ranked = sorted((replace(p, score=scores[p.passage.passage_id]) for p in items),
                    key=lambda p: (-p.score, p.passage.order_index, p.passage.passage_id))
    return items, select_context(ranked, CONFIG)


def rank_sections(available, vectors, queries, cap=BRANCH_CAP):
    """Round robin across distinct gap queries, globally bounded sections."""
    if not queries or not available:
        return [], 0
    rankings = [sorted(available, key=lambda nid: (-cosine_similarity(q, vectors[nid]), nid))
                for q in queries]
    selected = []
    while len(selected) < cap:
        changed = False
        for ranking in rankings:
            nid = next((n for n in ranking if n not in selected), None)
            if nid is not None:
                selected.append(nid)
                changed = True
            if len(selected) == cap:
                break
        if not changed:
            break
    return selected, len(available) * len(queries)


def load_inputs(a):
    previous = read(a.source)
    if (previous['experiment'] != 'upstream_hisem_qasper_retrieval_only'
            or previous['upstream_revision'] != REV or previous['retrieval'] != PARAMS
            or previous['embedding_revision'] != EMBED_REV):
        raise ValueError('Unexpected retrieval report')
    for key, path in (('dataset_sha256', a.dataset), ('manifest_sha256', a.manifest)):
        if sha(path) != previous[key]:
            raise ValueError('Changed benchmark input: ' + key)
    manifest = read(a.manifest)
    loader = QasperDatasetLoader(a.dataset)
    cases, issues = prepare_cases(loader, manifest)
    if len(cases) != 9 or any(i['status'] != 'heading_match' for i in issues):
        raise ValueError('Unexpected cohort or mapping issue')
    keys = {(c.document_id, c.question_id) for c in cases}
    old = {(r['document_id'], r['question_id']): r for r in previous['results']}
    if keys != set(old) or len(keys) != len(cases) or len(old) != len(previous['results']):
        raise ValueError('Cohort mismatch')
    inputs = {}
    for d in manifest['documents']:
        paper, did = d['paper_id'], d['document_id']
        folder = a.artifacts / paper
        tp, mp = folder / (paper + '_processed.json'), folder / 'source_map.json'
        metrics = read(folder / 'metrics.json')
        if (metrics != previous['artifacts'][did] or sha(tp) != metrics['tree_sha256']
                or sha(mp) != metrics['source_map_sha256']):
            raise ValueError('Frozen artifact changed: ' + paper)
        adapted = QasperDocumentAdapter().adapt(loader.get_document(paper), max_chars=manifest['passage_max_chars'])
        expected = build_hisem_artifact(adapted)
        tree, mapping = read(tp), read(mp)
        if (expected.content_hash != d['content_hash'] or mapping != expected.source_map
                or set(tree) != set(expected.nodes)):
            raise ValueError('Artifact provenance mismatch')
        for nid, n in tree.items():
            for k in ('id', 'parent_id', 'level', 'title', 'page_content', 'children', 'embedding'):
                if n[k] != expected.nodes[nid][k]:
                    raise ValueError('Changed node: ' + nid)
            if not n['knowledge_summary'].strip():
                raise ValueError('Missing node summary')
        inputs[did] = tree, mapping, adapted, passage_groups(mapping, adapted)
    candidates = {}
    for c in cases:
        key = (c.document_id, c.question_id)
        row = old[key]
        if row['question'] != c.question:
            raise ValueError('Question text mismatch')
        tree, mapping, adapted, _ = inputs[c.document_id]
        items = restore_candidates(row, tree, mapping, adapted)
        if score_units(c, retrieved_units(items)) != row['top15_evidence']:
            raise ValueError('Saved evidence score mismatch')
        candidates[key] = items
    return previous, cases, old, inputs, candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('experiments/qasper/hisem_original_retrieval_001.json'))
    p.add_argument('--artifacts', type=Path, default=Path('data/indexed/hisem_qasper_v2'))
    p.add_argument('--dataset', type=Path, default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest', type=Path, default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--server', default='http://127.0.0.1:11434')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    previous, cases, old, inputs, candidates = load_inputs(a)
    url = a.server.rstrip('/')
    with urlopen(url + '/api/tags', timeout=15) as response:
        tags = json.load(response)
    actual = {m['name']: m['digest'].removeprefix('sha256:') for m in tags['models']}
    if any(actual.get(k) != v for k, v in ((MODEL, MODEL_REV), (EMBED, EMBED_REV))):
        raise ValueError('Unexpected model revision')
    emb = OpenAICompatibleEmbeddingModel(model_name=EMBED, model_revision=EMBED_REV,
        dimension=1024, base_url=url+'/v1', api_key='ollama', batch_size=4, normalize=True)
    llm = OpenAICompatibleLLM(model_name=MODEL, base_url=url+'/v1', api_key='ollama',
        temperature=0.0, json_mode=True, timeout=300.0)
    decomposer = OriginalQuestionDecomposer(llm, DecompositionConfig(max_requirements=3))
    assessor = GapAwareCoverageAssessor(llm)
    caches, precompute = {}, {}
    for did, (tree, mapping, adapted, groups) in inputs.items():
        start = perf_counter()
        passages = [p.passage for ps in groups.values() for p in ps]
        section_ids = sorted(n for n in tree if mapping[n])
        pv = emb.embed_documents([p.original_text for p in passages])
        sv = emb.embed_documents([tree[n]['title'] + tree[n]['knowledge_summary'] for n in section_ids])
        if len(pv) != len(passages) or len(sv) != len(section_ids):
            raise ValueError('Embedding count mismatch')
        caches[did] = dict(zip((p.passage_id for p in passages), pv)), dict(zip(section_ids, sv))
        precompute[did] = {'passages': len(pv), 'sections': len(sv), 'seconds': perf_counter()-start}
        print('Shared cache', did, precompute[did], flush=True)
    results = {arm: [] for arm in ARMS}
    for i, c in enumerate(cases):
        key = (c.document_id, c.question_id)
        row = old[key]
        tree, mapping, _, groups = inputs[c.document_id]
        pv, sv = caches[c.document_id]
        initial = candidates[key]
        start = perf_counter()
        q = emb.embed_query(c.question)
        scores = {pid: cosine_similarity(q, v) for pid, v in pv.items()}
        rank_seconds = perf_counter()-start
        _, initial_final = pack(initial, groups, [], scores)
        available = frontier(tree, mapping, [m['node_id'] for m in row['matches']])
        start = perf_counter()
        wider, wider_evals = rank_sections(available, sv, [q])
        wider_seconds = perf_counter()-start
        start = perf_counter()
        meta_start = len(llm.generation_metadata)
        decomposition = decomposer.decompose(c.question)
        coverage = assessor.assess(c.question, decomposition.requirements, [x.passage for x in initial_final])
        gap_meta = llm.generation_metadata[meta_start:]
        assessments = {x.requirement_id: x for x in coverage.assessments}
        queries = list(dict.fromkeys(getattr(assessments[r.requirement_id], 'recovery_query', '') or r.focused_query
                                     for r in coverage.unresolved_requirements))
        extra_queries = [t for t in queries if t != c.question] if available else []
        gap_vec = {c.question: q, **{t: emb.embed_query(t) for t in extra_queries}}
        targeted, target_evals = rank_sections(available, sv, [gap_vec[t] for t in queries] if available else [])
        target_seconds = perf_counter()-start
        plans = {'rerank_only': ([], 0, 0.0), 'unconditional_wider': (wider, wider_evals, wider_seconds),
                 'targeted_recovery': (targeted, target_evals, target_seconds)}
        # Rotate order to reduce warm-up effects. Same answer prompt in every arm.
        for arm in ARMS[i%3:] + ARMS[:i%3]:
            additional, evaluations, extra_seconds = plans[arm]
            start = perf_counter()
            items, final = pack(initial, groups, additional, scores)
            offset = len(llm.generation_metadata)
            final_coverage = None
            if arm == 'targeted_recovery':
                final_coverage = assessor.assess(c.question, decomposition.requirements, [x.passage for x in final])
            answer, cites, error, calls, lengths = direct_with_titles(llm, c.question, final)
            elapsed = perf_counter()-start
            by_id = {x.passage.passage_id: x.passage for x in final}
            cited = source_units(s for pid in cites for s in by_id[pid].source_spans)
            result = {'document_id': c.document_id, 'question_id': c.question_id, 'question': c.question,
                'prediction': answer, 'error': error,
                'answer_f1': 0.0 if error else max(answer_f1(answer,r.answer) for r in c.references),
                'evidence': {'retrieved': score_units(c,retrieved_units(items)), 'final': score_units(c,retrieved_units(final)), 'cited': score_units(c,cited)},
                'initial_candidate_ids': [x.passage.passage_id for x in initial],
                'retrieved_passage_ids': [x.passage.passage_id for x in items],
                'eligible_sections': available, 'recovered_sections': additional,
                'recovered_passage_ids': [x.passage.passage_id for n in additional for x in groups[n]],
                'final_passage_ids': [x.passage.passage_id for x in final], 'cited_passage_ids': list(cites),
                'context_chars': len(serialize_evidence(final)),
                'similarity_evaluations': len(scores)+evaluations,
                'embedding_calls': 1 + (len(extra_queries) if arm=='targeted_recovery' else 0),
                'seconds': rank_seconds+extra_seconds+elapsed,
                'llm_calls': calls + (len(gap_meta)+final_coverage.attempts if final_coverage is not None else 0),
                'prompt_chars_per_attempt': lengths, 'generation_metadata': llm.generation_metadata[offset:],
                'source_retrieval_seconds': row['seconds'],
                'source_retrieval_similarity_evaluations': row['similarity_evaluations'],
                'source_retrieval_embedding_calls': row['embedding_calls'],
                'final_evidence': [asdict(x) for x in final]}
            if final_coverage is not None:
                result.update(decomposition=asdict(decomposition), initial_coverage=asdict(coverage),
                              final_coverage=asdict(final_coverage), gap_queries=queries,
                              assessment_metadata=gap_meta,
                              unresolved_requirements=[r.requirement_id for r in final_coverage.unresolved_requirements])
            results[arm].append(result)
            print(arm, c.question, 'F1:', round(result['answer_f1'],4), 'final recall:', result['evidence']['final']['recall'], 'recovered sections:',len(additional),flush=True)
    report = {'experiment':'frozen_hisem_rerank_and_cross_section_recovery_ablation', 'source_sha256':sha(a.source),
        'dataset_sha256':previous['dataset_sha256'], 'manifest_sha256':previous['manifest_sha256'],
        'upstream_revision':REV, 'artifacts':previous['artifacts'], 'models':{MODEL:MODEL_REV,EMBED:EMBED_REV},
        'configuration':{'context':asdict(CONFIG),'branch_cap':BRANCH_CAP,'max_rounds':1,'temperature':0.0,'answer_max_tokens':256},
        'shared_embedding_precompute':precompute, 'summary':{arm:summarize(rs) for arm,rs in results.items()},
        'results':results, 'limitations':[
            'Nine development questions; not held-out or final evaluation.',
            'Original HiSem rankings replayed; timings exclude original retrieval and shared cache construction.',
            'Unselected evidence-bearing sections exclude ancestors/descendants of returned nodes; no original pruning traces available.',
            'One-round research adapter using existing assessment and decomposition, not the complete EcoRAG expander.',
            'All arms use original-question raw-passage cosine ranking, with equal final context limits.',
            'Coverage is assessed on packed context, not all retrieved candidates; final coverage advisory, not a generation hard gate.',
            'Gold only used for scoring and frozen cohort validation; no reference evidence in retrieval or generation.',
            'Initial unrestricted recall already saturated; no guarantee of recovery gain.',
            'No source-summary regeneration or changes to frozen artifacts.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,report)
    print(json.dumps(report['summary'],indent=2),flush=True)

if __name__ == '__main__':
    main()
