"""B17.0: paired 3B/7B oracle evidence diagnostic, not a deployable RAG method.

Use all mapped reference source units verbatim, never reference answers in prompts.
No retrieval, indexing, or changes to shared modules. Reuse B15 generation helper.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from statistics import mean

from scripts.run_hisem_qasper_retrieval import read, sha, write
from scripts.run_hisem_reference import direct_with_titles, score_units
from ecorag.benchmarks.qasper_loader import QasperDatasetLoader
from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
from ecorag.evaluation.qasper_cases import prepare_cases
from ecorag.evaluation.answer_metrics import answer_f1
from ecorag.evaluation.evidence_metrics import source_units, retrieved_units
from ecorag.core.schemas import Passage, BenchmarkSourceSpan
from ecorag.online.retrieval_types import RetrievedPassage
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.requirement_types import Requirement
from ecorag.online.evidence_aliases import EvidenceAliases
from ecorag.models.llm_client import OpenAICompatibleLLM

MODELS = {
    'qwen2.5:3b': '357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b',
    'qwen2.5:7b': '845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e',
}


def oracle_items(case, adapted):
    """Union of all mapped paragraph/caption references, in source order."""
    ids = set().union(*(r.evidence_ids for r in case.references))
    if not ids:
        raise ValueError('No mapped evidence for diagnostic: ' + case.question_id)
    items = []
    for i, unit in enumerate(adapted.source_units):
        uid = unit.source_unit_id
        if uid not in ids:
            continue
        text = unit.original_text
        owner = adapted.hierarchy.block_to_leaf[uid]
        # Full source unit, rather than a subset of its 600-character chunks.
        passage = Passage(passage_id=uid + '::oracle', document_id=case.document_id,
            node_id=owner, original_text=text,
            section_path=[adapted.document.title, *unit.section_path],
            source_spans=[BenchmarkSourceSpan(source_unit_id=uid, char_start=0, char_end=len(text))],
            order_index=i)
        items.append(RetrievedPassage(passage=passage, score=1.0, node_id=owner))
    if len(items) != len(ids) or retrieved_units(items) != ids:
        raise ValueError('Oracle source mapping mismatch')
    for item in items:
        p = item.passage
        s = p.source_spans[0]
        text = adapted.passages.resolver.get_benchmark_unit_text(
            case.document_id, adapted.document.version, s.source_unit_id)
        if p.original_text != text or s.char_end != len(text):
            raise ValueError('Source text reconstruction mismatch')
    return items


def prompt_for(case, items):
    aliases = EvidenceAliases([x.passage for x in items])
    records = [{'id': aliases.alias(x.passage.passage_id),
                'section_path': list(x.passage.section_path), 'text': x.passage.original_text}
               for x in items]
    return IndependentAnswerGenerator.build_prompt(case.question,
        Requirement('R1', case.question, case.question), False, records)


def evaluate(llm, case, items):
    offset = len(llm.generation_metadata)
    t = perf_counter()
    answer, citations, error, calls, lengths = direct_with_titles(llm, case.question, items)
    meta = llm.generation_metadata[offset:]
    by_id = {x.passage.passage_id: x.passage for x in items}
    cited = source_units(s for pid in citations for s in by_id[pid].source_spans)
    return dict(document_id=case.document_id, question_id=case.question_id,
        question=case.question, prediction=answer, error=error,
        answer_f1=0.0 if error else max(answer_f1(answer, r.answer) for r in case.references),
        references=[dict(answer=r.answer, answer_type=r.answer_type,
            source_ids=sorted(r.evidence_ids), heading_evidence=list(r.heading_evidence)) for r in case.references],
        oracle_source_ids=sorted(retrieved_units(items)),
        evidence={'final': score_units(case, retrieved_units(items)), 'cited': score_units(case, cited)},
        context_chars=len(serialize_evidence(items)), final_passage_ids=list(by_id),
        cited_passage_ids=list(citations), llm_calls=calls, seconds=perf_counter()-t,
        prompt_chars_per_attempt=lengths, generation_metadata=meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest', type=Path, default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--source', type=Path, default=Path('experiments/qasper/hisem_matched_answers_001.json'))
    p.add_argument('--server', default='http://127.0.0.1:11434')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    prior = read(a.source)
    if prior['experiment'] != 'upstream_hisem_matched_context_answer_replay':
        raise ValueError('Expected B16.7 source report')
    if prior['llm_revision'] != MODELS['qwen2.5:3b']:
        raise ValueError('Source model revision changed')
    for field,path in [('dataset_sha256',a.dataset),('manifest_sha256',a.manifest)]:
        if prior[field] != sha(path):
            raise ValueError('Frozen input mismatch: '+field)
    manifest = read(a.manifest)
    loader = QasperDatasetLoader(a.dataset)
    cases, issues = prepare_cases(loader,manifest)
    if any(i['status'] != 'heading_match' for i in issues):
        raise ValueError('Blocking source mapping issue')
    old = {(r['document_id'],r['question_id']):r for r in prior['results']}
    if len(cases) != 9 or len(old) != len(prior['results']) or set(old) != {(c.document_id,c.question_id) for c in cases}:
        raise ValueError('Pilot cohort mismatch')
    adapted = {d['document_id']:QasperDocumentAdapter().adapt(loader.get_document(d['paper_id']),
        max_chars=manifest['passage_max_chars']) for d in manifest['documents']}
    tasks = []
    for c in cases:
        key = (c.document_id,c.question_id)
        if c.question != old[key]['question']:
            raise ValueError('Question text mismatch')
        items = oracle_items(c,adapted[c.document_id])
        prompt = prompt_for(c,items)
        # Conservative character guard for this fixed pilot, not an exact token count.
        if len(prompt)>6000:
            raise ValueError('Oracle prompt exceeds preflight character guard; do not truncate')
        tasks.append((c,items))
        print('Preflight:', c.question, '| units:',len(items),'| prompt chars:',len(prompt),flush=True)
    server=a.server.rstrip('/')
    with urlopen(server+'/api/tags',timeout=15) as response:
        tags={m['name']:m['digest'].removeprefix('sha256:') for m in json.load(response)['models']}
    for name,digest in MODELS.items():
        if tags.get(name)!=digest:
            raise ValueError('Installed model digest mismatch: '+name)
    results={}
    for name in MODELS:
        llm=OpenAICompatibleLLM(model_name=name,base_url=server+'/v1',api_key='ollama',
            temperature=0.0,json_mode=True,timeout=300.0)
        rows=[]
        for c,items in tasks:
            row=evaluate(llm,c,items)
            row['previous_matched_3b_f1']=old[(c.document_id,c.question_id)]['answer_f1']
            rows.append(row)
            print(name,c.question,'F1:',round(row['answer_f1'],4),'Prediction:',row['prediction'],
                  'Error:',row['error'],flush=True)
        results[name]=rows
    summary={name:dict(questions=len(rows),answer_f1=mean(r['answer_f1'] for r in rows),
        generation_failures=sum(r['error'] is not None for r in rows),
        mean_seconds=mean(r['seconds'] for r in rows)) for name,rows in results.items()}
    report=dict(experiment='oracle_mapped_evidence_paired_model_diagnostic',source_sha256=sha(a.source),
        dataset_sha256=sha(a.dataset),manifest_sha256=sha(a.manifest),models=MODELS,
        configuration=dict(temperature=0.0,max_answer_tokens=256,prompt='B15 direct_with_titles',
            oracle='union_of_all_mapped_reference_units_verbatim_in_source_order',
            prompt_character_guard=6000,assumed_context_tokens=4096),
        previous_matched_3b_summary=prior['summary'],summary=summary,results=results,
        limitations=['Gold evidence used only in this diagnostic, never as deployable retrieval.',
            'Reference answers are used only for scoring and report, not model input.',
            'Union of annotations can include alternative evidence; heading-only annotations not injected.',
            'Full units remove passage cap; this is not matched-budget baseline or theoretical upper bound.',
            'Prompt character guard and response metadata cannot guarantee absence of server truncation.',
            'Nine development questions; lexical F1 does not establish semantic correctness.'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,report)
    print(json.dumps(summary,indent=2),flush=True)
    print('Saved:',a.output,flush=True)


if __name__=='__main__':
    main()
