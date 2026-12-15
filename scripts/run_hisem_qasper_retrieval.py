"""Execute the pinned HiSem-RAG retrieval code on reconstructed QASPER trees.

Original code is loaded in an isolated temporary directory using its own venv.
This diagnostic does not generate answers or modify either repository.
Upstream: CharmingDaiDai/HiSem-RAG, CC BY-NC-SA 4.0.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import mean
from time import perf_counter
from urllib.request import urlopen

REV = 'd25bbed5b64a380213bef3479d2c2f75fb7e494a'
EMBED = 'bge-m3:latest'
EMBED_REV = '7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab'
PARAMS = dict(beta=.9, gamma=.8, theta_min=.3, k_min=1, k_max=7, max_depth=5, max_results=15)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def worker():
    # Called only in the original HiSem environment and temporary workdir.
    import main as upstream
    tasks = read('tasks.json')
    base = upstream.EmbeddingTool('ollama', tasks['server'] + '/v1', EMBED)
    class CountingEmbedding:
        calls = 0
        def create_embedding(self, texts):
            self.calls += 1
            values = base.create_embedding(texts)
            if values is None or len(values) != len(texts):
                raise RuntimeError('Original embedding call failed')
            if any(len(v) != 1024 for v in values):
                raise RuntimeError('Unexpected embedding dimension')
            return values
    embedding = CountingEmbedding()
    original_cosine = upstream.compute_cosine_similarity
    count = 0
    def counted_cosine(a, b):
        nonlocal count
        count += 1
        return original_cosine(a, b)
    upstream.compute_cosine_similarity = counted_cosine
    trees = {}
    results = []
    for task in tasks['cases']:
        did = task['document_id']
        if did not in trees:
            root, nodes = upstream.load_nodes_from_file(task['tree'])
            if root is None:
                raise RuntimeError('Cannot load tree: ' + did)
            trees[did] = root, nodes
        root, nodes = trees[did]
        count = 0
        before = embedding.calls
        start = perf_counter()
        # QASPER does not provide a public exam-type prefix.
        matches = upstream.hierarchical_search(task['question'], root, nodes, embedding)
        elapsed = perf_counter() - start
        selected = matches[:PARAMS['max_results']]
        rows = [{'node_id': n.id, 'title': n.title, 'score': float(s),
                 'leaf': upstream.is_leaf_node(n, nodes), 'content_chars': len(n.page_content)}
                for n, s in matches]
        # Same document-block layout as upstream, without its exam prompt.
        context = '\n'.join(f'\u3010\u6587\u6863{i}\u3011\n\u6807\u9898: {n.title}\n\u5185\u5bb9:\n{n.page_content}\n'
                            for i, (n, _) in enumerate(selected, 1))
        results.append({'document_id': did, 'question_id': task['question_id'],
                        'matches': rows, 'top15_context_chars': len(context),
                        'similarity_evaluations': count, 'embedding_calls': embedding.calls-before,
                        'seconds': elapsed})
        print('Retrieved', task['question_id'], len(matches), 'nodes; context chars:', len(context), flush=True)
    write('worker_results.json', results)


def main():
    from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
    from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
    from ecorag.offline.hisem_artifacts import build_hisem_artifact
    from ecorag.evaluation.qasper_cases import prepare_cases
    from ecorag.evaluation.evidence_metrics import evidence_score
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, default=Path('../HiSem-RAG'))
    p.add_argument('--artifacts', type=Path, default=Path('data/indexed/hisem_qasper_v2'))
    p.add_argument('--dataset', type=Path, default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest', type=Path, default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--server', default='http://127.0.0.1:11434')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    repo = a.upstream.resolve()
    if git(repo, 'rev-parse', 'HEAD').decode().strip() != REV:
        raise ValueError('Upstream revision mismatch')
    py = repo / '.venv/Scripts/python.exe'
    if not py.is_file():
        raise FileNotFoundError(py)
    server = a.server.rstrip('/')
    with urlopen(server + '/api/tags', timeout=15) as response:
        tags = json.load(response)
    if {m['name']: m['digest'].removeprefix('sha256:') for m in tags['models']}.get(EMBED) != EMBED_REV:
        raise ValueError('Embedding model revision mismatch')
    manifest = read(a.manifest)
    loader = QasperDatasetLoader(a.dataset)
    cases, issues = prepare_cases(loader, manifest)
    if not cases or any(i['status'] != 'heading_match' for i in issues):
        raise ValueError('Empty cohort or blocking evidence mapping issue')
    keys = {(c.document_id,c.question_id) for c in cases}
    if len(keys) != len(cases):
        raise ValueError('Duplicate case')
    hashes = {'dataset_sha256': sha(a.dataset), 'manifest_sha256': sha(a.manifest)}
    maps, paths, artifacts = {}, {}, {}
    for d in manifest['documents']:
        paper, did = d['paper_id'], d['document_id']
        folder = a.artifacts / paper
        tree, side = folder / (paper + '_processed.json'), folder / 'source_map.json'
        metrics = read(folder / 'metrics.json')
        for k, v in {**hashes, 'document_id': did, 'content_hash': d['content_hash'],
                     'tree_sha256': sha(tree), 'source_map_sha256': sha(side),
                     'upstream_revision': REV, 'mode': 'enriched',
                     'enrichment_max_tokens': 1200}.items():
            if metrics.get(k) != v:
                raise ValueError('Artifact mismatch: ' + paper + ' ' + k)
        adapted = QasperDocumentAdapter().adapt(loader.get_document(paper), max_chars=manifest['passage_max_chars'])
        expected = build_hisem_artifact(adapted)
        actual, mapping = read(tree), read(side)
        if expected.content_hash != d['content_hash'] or mapping != expected.source_map or set(actual) != set(expected.nodes):
            raise ValueError('Artifact structure/provenance mismatch: ' + paper)
        for nid, n in actual.items():
            for k in ('id','parent_id','level','title','page_content','children','embedding'):
                if n[k] != expected.nodes[nid][k]:
                    raise ValueError('Node mismatch: ' + nid + ' ' + k)
            if not n['knowledge_summary'].strip():
                raise ValueError('Missing summary: ' + nid)
        maps[did], paths[did], artifacts[did] = mapping, str(tree.resolve()), metrics
    task_list = [{'document_id': c.document_id, 'question_id': c.question_id,
                  'question': c.question, 'tree': paths[c.document_id]} for c in cases]
    with tempfile.TemporaryDirectory(prefix='hisem_qasper_') as temp:
        temp = Path(temp)
        # Export exactly the pinned tracked files, not working-tree copies.
        for name in ('main.py','MyNode.py','xinference_utils.py','evaluate.py','LICENSE'):
            (temp / name).write_bytes(git(repo,'show',REV+':'+name))
        config = {'paths': {'base_path':str(temp/'run'),'questions_dir':str(temp),
                            'processed_docs_dir':str(temp),'logs_dir':'logs','results_dir':'res'},
                  'models': {'local': {'api_key':'ollama','base_url':server+'/v1','embedding_model':EMBED},
                             'ollama': {'api_key':'ollama','base_url':server+'/v1','model_name':'qwen2.5:3b'}, 'active_llm':'ollama'},
                  'retrieval':PARAMS,'system':{'threads':1,'eval_threads':1,'log_level':'INFO','experiment_name':'qasper_retrieval_only'}}
        # JSON is valid YAML; upstream reads this file with yaml.safe_load.
        write(temp/'config.yaml',config)
        write(temp/'tasks.json', {'server':server,'cases':task_list})
        (temp/'worker.py').write_bytes(Path(__file__).read_bytes())
        subprocess.run([str(py),'-X','utf8','worker.py','--worker'], cwd=temp, check=True)
        rows = read(temp/'worker_results.json')
    if len(rows) != len(cases) or {(r['document_id'],r['question_id']) for r in rows} != keys:
        raise ValueError('Worker cohort mismatch')
    case_by_key = {(c.document_id,c.question_id):c for c in cases}
    for r in rows:
        c = case_by_key[(r['document_id'],r['question_id'])]
        mapping = maps[c.document_id]
        def units(matches):
            return sorted({s['source_unit_id'] for m in matches for s in mapping[m['node_id']]})
        def score(ids):
            refs = [ref for ref in c.references if ref.evidence_ids or not ref.heading_evidence]
            return asdict(max((evidence_score(ids, ref.evidence_ids) for ref in refs),key=lambda s:s.f1)) if refs else None
        r['question'] = c.question
        r['retrieved_source_ids'] = units(r['matches'])
        r['top15_source_ids'] = units(r['matches'][:15])
        r['retrieved_evidence'] = score(r['retrieved_source_ids'])
        r['top15_evidence'] = score(r['top15_source_ids'])
    summary = {'questions':len(rows),'mean_retrieval_seconds':mean(r['seconds'] for r in rows),
               'mean_embedding_calls':mean(r['embedding_calls'] for r in rows),
               'mean_similarity_evaluations':mean(r['similarity_evaluations'] for r in rows),
               'mean_top15_context_chars':mean(r['top15_context_chars'] for r in rows),
               'max_top15_context_chars':max(r['top15_context_chars'] for r in rows)}
    for stage in ('retrieved_evidence','top15_evidence'):
        values = [r[stage] for r in rows if r[stage] is not None]
        summary[stage] = {k:mean(v[k] for v in values) if values else None for k in ('precision','recall','f1')}
    report = {'experiment':'upstream_hisem_qasper_retrieval_only','upstream_revision':REV,
              'embedding_model':EMBED,'embedding_revision':EMBED_REV,'retrieval':PARAMS,
              **hashes,'artifacts':artifacts,'summary':summary,'results':rows,
              'limitations':['QASPER section reconstruction, not original indexing code.',
                             'No exam-type query prefix; no answer generation.',
                             'Top15 context is unbudgeted; not necessarily usable by the local LLM.',
                             'Source-unit evidence metrics exclude heading-only annotations.',
                             'Node embeddings cached within each document during this run; query embeddings always fresh.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,report)
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved:',a.output,flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        main()
