"""Standalone raw-text Top-K QASPER pilot. Run from repository root."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.request import urlopen

from ecorag.online.flat_retriever import FlatRetriever, chunk_units
from ecorag.models.embedding_client import OpenAICompatibleEmbeddingModel
from ecorag.models.llm_client import OpenAICompatibleLLM
from ecorag.models.hosted_llm_client import HostedLLMClient
from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import evidence_score, source_units
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.evidence_aliases import EvidenceAliases
from ecorag.online.json_output import StructuredOutputError

EMBED='bge-m3:latest'
REV='7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(case, passages):
    units=source_units(s for p in passages for s in p.source_spans)
    refs=[r for r in case.references if r.evidence_ids or not r.heading_evidence]
    return asdict(max((evidence_score(units,r.evidence_ids) for r in refs),key=lambda s:s.f1)) if refs else dict(precision=None,recall=None,f1=None)


def answer(llm, question, passages, budget):
    aliases=EvidenceAliases(passages)
    records=[dict(id=aliases.alias(p.passage_id),text=p.original_text) for p in passages]
    if not records:
        return 'Unanswerable',(),None,[]
    base=IndependentAnswerGenerator.build_prompt(question,None,False,records)
    prompt=base
    raw=[]
    for _ in range(2):
        response=llm.generate(prompt,max_tokens=budget)
        raw.append(response)
        try:
            text,ids=IndependentAnswerGenerator._parse(response,aliases)
            return text or 'Unanswerable',ids,None,raw
        except StructuredOutputError as exc:
            error=str(exc)
            prompt=base+'\nPrevious output failed validation: '+error
    return '',(),error,raw


def main():
    import tiktoken
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest',type=Path,default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--server',default='http://127.0.0.1:11434')
    p.add_argument('--model',default='qwen2.5:3b')
    p.add_argument('--hosted-url')
    p.add_argument('--api-key-env',default='GROQ_API_KEY')
    p.add_argument('--token-parameter',default='max_completion_tokens')
    p.add_argument('--reasoning-effort')
    p.add_argument('--answer-tokens',type=int,default=256)
    p.add_argument('--chunk-tokens',type=int,default=100)
    p.add_argument('--top-k',type=int,default=6)
    p.add_argument('--context-tokens',type=int,default=2000)
    p.add_argument('--retrieval-only',action='store_true')
    a=p.parse_args()
    if min(a.chunk_tokens,a.top_k,a.context_tokens,a.answer_tokens)<1: p.error('Budgets must be positive')
    if a.output.exists(): raise FileExistsError(a.output)
    if sha(a.dataset)!='2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93' or sha(a.manifest)!='ef93c6f5c45c4dac5d8eed575127e04e57e987a809d600c2f41aa8765bee336f':
        raise ValueError('Frozen pilot input changed')
    with urlopen(a.server.rstrip('/')+'/api/tags',timeout=15) as r:
        models={m['name']:m['digest'].removeprefix('sha256:') for m in json.load(r)['models']}
    if models.get(EMBED)!=REV: raise ValueError('Embedding revision mismatch')
    base=a.server.rstrip('/')+'/v1'
    emb=OpenAICompatibleEmbeddingModel(model_name=EMBED,model_revision=REV,base_url=base,api_key='ollama',batch_size=4)
    llm=None
    if not a.retrieval_only:
        if a.hosted_url:
            llm=HostedLLMClient(model_name=a.model,base_url=a.hosted_url,api_key_env=a.api_key_env,token_parameter=a.token_parameter,reasoning_effort=a.reasoning_effort)
        else:
            if a.model not in models: raise ValueError('Local model not installed')
            llm=OpenAICompatibleLLM(model_name=a.model,base_url=base,api_key='ollama',temperature=0,json_mode=True)
    tokenizer=tiktoken.get_encoding('cl100k_base')
    manifest=json.loads(a.manifest.read_text(encoding='utf-8-sig'))
    loader=QasperDatasetLoader(a.dataset)
    cases,issues=prepare_cases(loader,manifest)
    if len(cases)!=9 or any(i['status']!='heading_match' for i in issues): raise ValueError('Unexpected pilot cohort')
    rows=[]; offline=[]
    for d in manifest['documents']:
        doc=QasperDocumentAdapter().adapt(loader.get_document(d['paper_id']),max_chars=manifest['passage_max_chars'])
        if doc.document.content_hash!=d['content_hash']: raise ValueError('Document changed')
        did=d['document_id']; t=perf_counter()
        chunks=chunk_units(did,doc.source_units,tokenizer,a.chunk_tokens)
        index=FlatRetriever(chunks,emb)
        offline.append(dict(document_id=did,chunks=len(chunks),seconds=perf_counter()-t))
        for c in cases:
            if c.document_id!=did: continue
            t=perf_counter(); hits=index.retrieve(c.question,a.top_k); elapsed=perf_counter()-t
            retrieved=[h.passage for h in hits]; final=[]
            for passage in retrieved:
                if len(tokenizer.encode_ordinary('\n\n'.join(x.original_text for x in final+[passage])))<=a.context_tokens: final.append(passage)
            row=dict(document_id=did,question_id=c.question_id,question=c.question,retrieved=[dict(passage=asdict(h.passage),score=h.score) for h in hits],final_ids=[x.passage_id for x in final],retrieved_evidence=score(c,retrieved),final_evidence=score(c,final),retrieval_seconds=elapsed,similarity_evaluations=len(chunks))
            if llm:
                t=perf_counter(); offset=len(llm.generation_metadata)
                prediction,ids,error,raw=answer(llm,c.question,final,a.answer_tokens)
                row.update(prediction=prediction,cited_ids=ids,error=error,raw_responses=raw,answer_f1=0 if error else max(answer_f1(prediction,r.answer) for r in c.references),cited_evidence=score(c,[x for x in final if x.passage_id in ids]),generation_seconds=perf_counter()-t,generation_metadata=llm.generation_metadata[offset:])
            rows.append(row); print(c.question,row['final_evidence'],row.get('answer_f1'),flush=True)
    summary={'questions':len(rows)}
    for key in ('retrieved_evidence','final_evidence','cited_evidence'):
        if key in rows[0]:
            summary[key]={m:mean(v) if (v:=[r[key][m] for r in rows if r[key][m] is not None]) else None for m in ('precision','recall','f1')}
    if llm: summary.update(answer_f1=mean(r['answer_f1'] for r in rows),generation_failures=sum(r['error'] is not None for r in rows))
    report=dict(experiment='standalone_normal_rag',dataset_sha256=sha(a.dataset),manifest_sha256=sha(a.manifest),embedding_model=EMBED,embedding_revision=REV,representation='raw_text',answer_model=a.model if llm else None,local_answer_digest=models.get(a.model) if llm and not a.hosted_url else None,configuration=dict(top_k=a.top_k,chunk_tokens=a.chunk_tokens,context_tokens=a.context_tokens,answer_tokens=a.answer_tokens,tokenizer='cl100k_base',tokenizer_version=tiktoken.__version__,temperature=0,hosted_url=a.hosted_url,reasoning_effort=a.reasoning_effort),offline=offline,summary=summary,results=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
