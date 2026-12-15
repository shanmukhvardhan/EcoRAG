"""Pinned upstream RAPTOR, local Ollama models, QASPER pilot.
Run from EcoRAG with its Python. A worker uses the sibling RAPTOR venv.
No upstream files or existing indexes are changed. Native node text is used
for answer generation; source-unit evidence scores are deliberately absent.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import types
from urllib.request import urlopen

REV = '7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767'
DATA_SHA = '2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93'
MANIFEST_SHA = 'ef93c6f5c45c4dac5d8eed575127e04e57e987a809d600c2f41aa8765bee336f'
EMBED = 'bge-m3:latest'
LLM = 'qwen2.5:3b'
DIGESTS = {EMBED: '7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab',
           LLM: '357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b'}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def verify_models(server):
    with urlopen(server.rstrip('/') + '/api/tags', timeout=15) as r:
        found = {m['name']: m['digest'].removeprefix('sha256:') for m in json.load(r)['models']}
    for name, digest in DIGESTS.items():
        if found.get(name) != digest:
            raise ValueError('Unexpected model digest: ' + name)


def verify_repo(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != REV or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('RAPTOR tracked checkout must be clean at ' + REV)


def load_upstream(repo):
    # Worker-only import boundary: bypass eager package exports for optional
    # FAISS/transformer QA modules; unused SBERT must fail if instantiated.
    # All clustering, chunking, tree and retrieval code is imported unchanged.
    pkg = types.ModuleType('raptor')
    pkg.__path__ = [str(repo / 'raptor')]
    sys.modules['raptor'] = pkg
    optional = types.ModuleType('sentence_transformers')
    class DisabledSBERT:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('SBERT is disabled; this experiment uses Ollama BGE-M3')
    optional.SentenceTransformer = DisabledSBERT
    sys.modules['sentence_transformers'] = optional
    modules = [importlib.import_module('raptor.' + name) for name in (
        'EmbeddingModels', 'SummarizationModels', 'cluster_tree_builder',
        'tree_retriever', 'tree_structures')]
    return modules


def worker(a):
    import numpy as np
    import tiktoken
    from openai import OpenAI
    from importlib.metadata import version
    repo = a.repo.resolve()
    verify_repo(repo)
    verify_models(a.server)
    em, sm, cb, tr, ts = load_upstream(repo)
    tokenizer = tiktoken.get_encoding('cl100k_base')
    client = OpenAI(base_url=a.server.rstrip('/') + '/v1', api_key='ollama', timeout=300, max_retries=0)

    class Embedding(em.BaseEmbeddingModel):
        def __init__(self):
            self.calls = 0
        def create_embedding(self, text):
            self.calls += 1
            v = client.embeddings.create(model=EMBED, input=[text.replace('\n', ' ')]).data[0].embedding
            x = np.asarray(v, dtype=np.float64)
            if x.shape != (1024,) or not np.isfinite(x).all() or np.linalg.norm(x) == 0:
                raise ValueError('Invalid BGE embedding')
            return x.tolist()

    class Summary(sm.BaseSummarizationModel):
        def __init__(self):
            self.metadata = []
        def summarize(self, context, max_tokens=100):
            # Upstream default summary length and instruction; local model, temp 0.
            messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
                        {'role': 'user', 'content': 'Write a summary of the following, including as many key details as possible: ' + context + ':'}]
            if len(tokenizer.encode(messages[1]['content'])) + max_tokens + 64 >= 4096:
                raise ValueError('Summary prompt exceeds conservative cl100k context guard')
            r = client.chat.completions.create(model=LLM, messages=messages, temperature=0, max_tokens=max_tokens)
            c = r.choices[0]
            u = r.usage
            meta = {'finish_reason': c.finish_reason, 'prompt_tokens': u.prompt_tokens if u else None,
                    'completion_tokens': u.completion_tokens if u else None}
            self.metadata.append(meta)
            if u and u.prompt_tokens + max_tokens >= 4096:
                raise ValueError('Summary prompt near/exceeds assumed local context: ' + str(meta))
            if not isinstance(c.message.content, str) or not c.message.content.strip():
                raise ValueError('Empty summary')
            # Native upstream accepts length-limited plain-text summaries; record, not hide.
            return c.message.content.strip()

    tasks = read(a.worker_input)
    docs, rows = {}, []
    for doc in tasks:
        did = doc['document_id']
        random.seed(224)
        np.random.seed(224)
        emb, summ = Embedding(), Summary()
        cfg = cb.ClusterTreeConfig(tokenizer=tokenizer, max_tokens=100, num_layers=5,
              summarization_length=100, embedding_models={'BGE': emb},
              cluster_embedding_model='BGE', summarization_model=summ)
        start = time.perf_counter()
        tree = cb.ClusterTreeBuilder(cfg).build_from_text(doc['text'], use_multithreading=False)
        elapsed = time.perf_counter() - start
        layers = {n.index: layer for layer, nodes in tree.layer_to_nodes.items() for n in nodes}
        if set(layers) != set(tree.all_nodes) or not tree.leaf_nodes:
            raise ValueError('Invalid tree layer membership')
        nodes = []
        for idx, n in sorted(tree.all_nodes.items()):
            if any(child not in layers or layers[child] >= layers[idx] for child in n.children):
                raise ValueError('Invalid tree child reference')
            nodes.append({'index': idx, 'layer': layers[idx], 'text': n.text,
                          'children': sorted(n.children), 'embedding': n.embeddings['BGE']})
        docs[did] = {'content_hash': doc['content_hash'], 'input_text_sha256': hashlib.sha256(doc['text'].encode()).hexdigest(),
                     'nodes': nodes, 'layer_sizes': {str(k): len(v) for k, v in tree.layer_to_nodes.items()},
                     'leaf_count': len(tree.leaf_nodes), 'node_count': len(nodes),
                     'offline_seconds': elapsed, 'offline_embedding_calls': emb.calls,
                     'summary_calls': len(summ.metadata), 'summary_metadata': summ.metadata,
                     'roots': sorted(tree.root_nodes)}
        print('RAPTOR built', did, docs[did]['layer_sizes'], 'summary calls:',len(summ.metadata),flush=True)
        config = tr.TreeRetrieverConfig(tokenizer=tokenizer, embedding_model=emb, context_embedding_model='BGE')
        retriever = tr.TreeRetriever(config, tree)
        leaves = tree.leaf_nodes
        flat_tree = ts.Tree(leaves, leaves, leaves, 0, {0:list(leaves.values())})
        flat = tr.TreeRetriever(config, flat_tree)
        for q in doc['questions']:
            for arm, ret, count in [('raptor',retriever,len(nodes)),('flat_chunk',flat,len(leaves))]:
                t = time.perf_counter()
                # Paper-style collapsed-tree budget; consider all nodes instead of API default top_k=10.
                selected, context = ret.retrieve_information_collapse_tree(q['question'], top_k=count,max_tokens=2000)
                rows.append({'document_id': did, **q, 'arm':arm,
                             'selected_node_ids':[n.index for n in selected], 'native_context':context,
                             'native_context_tokens':len(tokenizer.encode(context)),
                             'native_node_tokens':sum(len(tokenizer.encode(n.text)) for n in selected),
                             'similarity_evaluations':count, 'embedding_calls':1,
                             'retrieval_seconds':time.perf_counter()-t})
    write(a.worker_output, {'documents':docs,'results':rows,
        'dependencies':{n:version(n) for n in ('numpy','scipy','scikit-learn','umap-learn','tiktoken','openai')}})


def prepare_inputs(dataset, manifest):
    from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
    from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
    from ecorag.evaluation.qasper_cases import prepare_cases
    if sha(dataset) != DATA_SHA or sha(manifest) != MANIFEST_SHA:
        raise ValueError('Frozen dataset or manifest changed')
    m=read(manifest)
    loader=QasperDatasetLoader(dataset)
    cases,issues=prepare_cases(loader,m)
    if len(cases)!=9 or any(i['status']!='heading_match' for i in issues):
        raise ValueError('Pilot cohort or evidence mapping mismatch')
    tasks=[]
    for d in m['documents']:
        did=d['document_id']
        adapted=QasperDocumentAdapter().adapt(loader.get_document(d['paper_id']),max_chars=m['passage_max_chars'])
        if adapted.document.content_hash!=d['content_hash']:
            raise ValueError('Content hash mismatch: '+did)
        parts=[adapted.document.title]
        path=None
        for u in adapted.source_units:
            if not u.original_text.strip():
                continue
            if path!=u.section_path:
                parts.append(' > '.join(u.section_path))
                path=u.section_path
            parts.append(u.original_text)
        tasks.append({'document_id':did,'content_hash':d['content_hash'],'text':'\n\n'.join(parts),
                      'questions':[{'question_id':c.question_id,'question':c.question} for c in cases if c.document_id==did]})
    return tasks,cases


def evaluate(raw,cases,server):
    from statistics import mean
    from ecorag.core.schemas import Passage
    from ecorag.online.retrieval_types import RetrievedPassage
    from ecorag.online.context_types import ContextConfig
    from ecorag.online.context_builder import serialize_evidence
    from ecorag.evaluation.answer_metrics import answer_f1
    from ecorag.models.llm_client import OpenAICompatibleLLM
    from scripts.run_pilot_baselines import select_context
    from scripts.run_hisem_reference import direct_with_titles
    by_case={(c.document_id,c.question_id):c for c in cases}
    expected={(did,qid,arm) for did,qid in by_case for arm in ('raptor','flat_chunk')}
    actual={(r['document_id'],r['question_id'],r['arm']) for r in raw['results']}
    if actual!=expected or len(raw['results'])!=len(expected):
        raise ValueError('Worker result cohort mismatch')
    llm=OpenAICompatibleLLM(model_name=LLM,base_url=server.rstrip('/')+'/v1',api_key='ollama',temperature=0,json_mode=True,timeout=300)
    config=ContextConfig(max_passages=6,max_context_chars=4000)
    results=[]
    for row in raw['results']:
        did=row['document_id']; c=by_case[(did,row['question_id'])]
        if c.question!=row['question']:
            raise ValueError('Worker question mismatch')
        nodes={n['index']:n for n in raw['documents'][did]['nodes']}
        items=[]
        for pos,idx in enumerate(row['selected_node_ids']):
            node=nodes[idx]
            if row['arm']=='flat_chunk' and node['layer']!=0:
                raise ValueError('Flat arm contains summary')
            nid=f'{did}::raptor::{idx}'
            # Temporary prompt transport only. Summary text is generated, not original
            # evidence; no source spans or provenance claim is made for either arm.
            p=Passage(passage_id=nid,document_id=did,node_id=nid,original_text=node['text'],
                      section_path=[],source_spans=[],order_index=pos)
            items.append(RetrievedPassage(passage=p,score=0.0,node_id=nid))
        t=time.perf_counter(); final=select_context(items,config)
        offset=len(llm.generation_metadata)
        answer,cites,error,calls,lengths=direct_with_titles(llm,c.question,final)
        r={**row,'prediction':answer,'error':error,'answer_f1':0.0 if error else max(answer_f1(answer,ref.answer) for ref in c.references),
           'final_node_ids':[x.passage.passage_id for x in final],'cited_node_ids':list(cites),
           'context_chars':len(serialize_evidence(final)),'generation_seconds':time.perf_counter()-t,
           'llm_calls':calls,'prompt_chars_per_attempt':lengths,'generation_metadata':llm.generation_metadata[offset:]}
        results.append(r)
        print(row['arm'],c.question,'F1:',round(r['answer_f1'],4),'error:',error,flush=True)
    summary={}
    for arm in ('raptor','flat_chunk'):
        rows=[r for r in results if r['arm']==arm]
        summary[arm]={'questions':len(rows),'answer_f1':mean(r['answer_f1'] for r in rows),
            'generation_failures':sum(r['error'] is not None for r in rows),
            'mean_retrieval_seconds':mean(r['retrieval_seconds'] for r in rows),
            'mean_generation_seconds':mean(r['generation_seconds'] for r in rows),
            'mean_similarity_evaluations':mean(r['similarity_evaluations'] for r in rows),
            'mean_context_chars':mean(r['context_chars'] for r in rows),
            'mean_final_nodes':mean(len(r['final_node_ids']) for r in rows)}
    return summary,results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('../RAPTOR'))
    p.add_argument('--dataset',type=Path,default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest',type=Path,default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--server',default='http://127.0.0.1:11434')
    p.add_argument('--output',type=Path)
    p.add_argument('--worker-input',type=Path)
    p.add_argument('--worker-output',type=Path)
    a=p.parse_args()
    if a.worker_input:
        if not a.worker_output: p.error('--worker-output required')
        worker(a); return
    if not a.output: p.error('--output required')
    if a.output.exists(): raise FileExistsError(a.output)
    a.repo=a.repo.resolve()
    verify_repo(a.repo); verify_models(a.server)
    tasks,cases=prepare_inputs(a.dataset,a.manifest)
    exe=a.repo/'.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not exe.is_file(): raise FileNotFoundError(exe)
    # Save native result independently before starting answer generation.
    native=a.output.with_name(a.output.stem+'_native.json')
    if native.exists(): raise FileExistsError(native)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ecorag_raptor_') as tmp:
        inputs=Path(tmp)/'inputs.json'; write(inputs,tasks)
        env=os.environ.copy(); env.update({'NUMBA_NUM_THREADS':'2','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
        subprocess.run([str(exe),str(Path(__file__).resolve()),'--worker-input',str(inputs),'--worker-output',str(native.resolve()),'--repo',str(a.repo),'--server',a.server],check=True,env=env)
    raw=read(native)
    summary,results=evaluate(raw,cases,a.server)
    write(a.output,{'experiment':'upstream_raptor_and_flat_chunk_matched_answer_diagnostic',
          'upstream_revision':REV,'models':DIGESTS,'dataset_sha256':DATA_SHA,'manifest_sha256':MANIFEST_SHA,
          'native_report':str(native),'native_report_sha256':sha(native),'dependencies':raw['dependencies'],
          'configuration':{'chunk_tokens':100,'summary_tokens':100,'max_layers':5,'reduction_dimension':10,
                           'seed':224,'native_retrieval_tokens':2000,'native_top_k':'all nodes',
                           'answer_max_nodes':6,'answer_context_chars':4000,'answer_max_tokens':256,'temperature':0},
          'offline':{did:{k:v for k,v in d.items() if k!='nodes'} for did,d in raw['documents'].items()},
          'summary':summary,'results':results,'limitations':[
              'Original upstream algorithms, local model and QASPER adaptation, not published benchmark replication.',
              'Native sentence splitter can normalize punctuation and reorder fragments. No exact source-span mapping yet.',
              'Generated summary nodes are not verbatim evidence. Node citations only; no paragraph evidence scores.',
              'Same serialized character and item limits as HiSem, but nodes differ from EcoRAG passages; not strictly equivalent context.',
              'Native context preserved in separate report; answers use budget-matched selection of native nodes, not native full context.',
              'Local context guard is approximate; plain summaries reaching output limit are recorded.',
              'Nine development questions only; no held-out test.' ]})
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved:',a.output,'Native:',native,flush=True)


if __name__=='__main__':
    main()
