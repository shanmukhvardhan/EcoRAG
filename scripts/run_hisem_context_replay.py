"""B18.3: frozen B18 pools and gap queries, common focus-aware packing.

Diagnostic only: no new retrieval, assessor or index changes. Reuses the B13
MMR utility with advisory citations from the actually assessed initial context;
does not manufacture a coverage result for the larger candidate pool.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from scripts.run_hisem_recovery_ablation import (
    ARMS, CONFIG, BRANCH_CAP, load_inputs, frontier, read, sha, write,
    REV, MODEL, MODEL_REV, EMBED, EMBED_REV, direct_with_titles, score_units,
    summarize, answer_f1, retrieved_units, source_units, serialize_evidence,
    cosine_similarity, OpenAICompatibleEmbeddingModel, OpenAICompatibleLLM,
)


def focus_pack(items, vectors, relevance, cited, config=CONFIG):
    """Same B13 utility and focus order; no unassessed evidence is labelled supported."""
    items = list(items)
    ids = [x.passage.passage_id for x in items]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate candidate IDs')
    if not relevance:
        raise ValueError('Missing original question relevance')
    ranked = [replace(x, score=max(s[pid] for s in relevance.values()))
              for pid, x in zip(ids, items)]
    selected, available = [], set(range(len(items)))
    redundancy = [0.0] * len(items)
    comparisons = 0

    def add(focus=None):
        nonlocal comparisons
        if len(selected) >= config.max_passages:
            return False
        feasible = [i for i in available if len(serialize_evidence(
            [ranked[j] for j in selected] + [ranked[i]])) <= config.max_context_chars]
        if not feasible:
            return False
        def utility(i):
            rel = relevance[focus][ids[i]] if focus is not None else ranked[i].score
            bonus = 0.03 if ids[i] in cited else 0.0
            return (0.8 * rel - 0.2 * redundancy[i] + bonus,
                    -items[i].passage.order_index, -i)
        best = max(feasible, key=utility)
        selected.append(best)
        available.remove(best)
        for i in available:
            redundancy[i] = max(redundancy[i], cosine_similarity(vectors[ids[best]], vectors[ids[i]]))
            comparisons += 1
        return True

    for focus in relevance:
        if not add(focus):
            break
    while add():
        pass
    return [ranked[i] for i in selected], comparisons


def validate_replay(a, previous, cases, old, inputs, candidates, report):
    if (report['experiment'] != 'frozen_hisem_rerank_and_cross_section_recovery_ablation'
            or report['source_sha256'] != sha(a.source)
            or report['models'] != {MODEL: MODEL_REV, EMBED: EMBED_REV}
            or report['upstream_revision'] != REV
            or report['artifacts'] != previous['artifacts']
            or report['dataset_sha256'] != previous['dataset_sha256']
            or report['manifest_sha256'] != previous['manifest_sha256']
            or report['configuration'] != {'context':asdict(CONFIG),'branch_cap':BRANCH_CAP,
                                           'max_rounds':1,'temperature':0.0,'answer_max_tokens':256}):
        raise ValueError('Unexpected B18 source configuration')
    keys = {(c.document_id,c.question_id) for c in cases}
    rows = {}
    for arm in ARMS:
        raw = report['results'][arm]
        rows[arm] = {(r['document_id'],r['question_id']):r for r in raw}
        if set(rows[arm]) != keys or len(raw) != len(keys):
            raise ValueError('B18 cohort mismatch')
    plans = {}
    for c in cases:
        key = (c.document_id,c.question_id)
        tree, mapping, _, groups = inputs[c.document_id]
        initial = candidates[key]
        initial_ids = [p.passage.passage_id for p in initial]
        eligible = frontier(tree,mapping,[m['node_id'] for m in old[key]['matches']])
        target = rows['targeted_recovery'][key]
        control = rows['rerank_only'][key]
        coverage = target['initial_coverage']
        if (coverage['evidence_passage_ids'] != control['final_passage_ids']
                or target['decomposition']['original_question'] != c.question
                or coverage['requirements'] != target['decomposition']['requirements']):
            raise ValueError('Initial assessment provenance mismatch')
        cited = {pid for x in coverage['assessments'] for pid in x['supporting_passage_ids']}
        if not cited.issubset(coverage['evidence_passage_ids']):
            raise ValueError('Assessment cites unavailable evidence')
        focuses = list(dict.fromkeys([c.question] + [r['focused_query'] for r in coverage['requirements']]
                                    + target['gap_queries']))
        if any(not isinstance(x,str) or not x.strip() for x in focuses):
            raise ValueError('Invalid frozen query')
        pools = {}
        for arm in ARMS:
            r = rows[arm][key]
            extra = r['recovered_sections']
            if (r['question'] != c.question or r['initial_candidate_ids'] != initial_ids
                    or r['eligible_sections'] != eligible or not set(extra).issubset(eligible)
                    or len(set(extra)) != len(extra) or len(extra) > BRANCH_CAP
                    or (arm == 'rerank_only' and extra)):
                raise ValueError('Changed B18 candidate plan')
            added = [x for n in extra for x in groups[n]]
            items = list(initial) + added
            ids = [x.passage.passage_id for x in items]
            if (len(set(ids)) != len(ids) or ids != r['retrieved_passage_ids']
                    or [x.passage.passage_id for x in added] != r['recovered_passage_ids']
                    or not set(r['final_passage_ids']).issubset(ids)):
                raise ValueError('B18 candidate reconstruction mismatch')
            pools[arm] = items
        plans[key] = focuses,cited,pools
    return rows,plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('experiments/qasper/hisem_original_retrieval_001.json'))
    p.add_argument('--ablation',type=Path,default=Path('experiments/qasper/hisem_recovery_ablation_001.json'))
    p.add_argument('--artifacts',type=Path,default=Path('data/indexed/hisem_qasper_v2'))
    p.add_argument('--dataset',type=Path,default=Path('data/benchmarks/qasper/qasper-dev-v0.3.json'))
    p.add_argument('--manifest',type=Path,default=Path('configs/benchmarks/qasper_pilot_v0.3.json'))
    p.add_argument('--server',default='http://127.0.0.1:11434')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    previous,cases,old,inputs,candidates = load_inputs(a)
    old_rows,plans = validate_replay(a,previous,cases,old,inputs,candidates,read(a.ablation))
    url = a.server.rstrip('/')
    with urlopen(url+'/api/tags',timeout=15) as response:
        actual = {m['name']:m['digest'].removeprefix('sha256:') for m in json.load(response)['models']}
    if any(actual.get(k)!=v for k,v in ((MODEL,MODEL_REV),(EMBED,EMBED_REV))):
        raise ValueError('Unexpected model revision')
    emb = OpenAICompatibleEmbeddingModel(model_name=EMBED,model_revision=EMBED_REV,
        dimension=1024,base_url=url+'/v1',api_key='ollama',batch_size=4,normalize=True)
    llm = OpenAICompatibleLLM(model_name=MODEL,base_url=url+'/v1',api_key='ollama',
        temperature=0.0,json_mode=True,timeout=300.0)
    cache,precompute = {},{}
    for did,(_,_,_,groups) in inputs.items():
        start = perf_counter()
        passages = [x.passage for ps in groups.values() for x in ps]
        vectors = emb.embed_documents([p.original_text for p in passages])
        if len(vectors)!=len(passages):
            raise ValueError('Passage embedding count mismatch')
        cache[did] = dict(zip((p.passage_id for p in passages),vectors))
        precompute[did] = {'passages':len(vectors),'seconds':perf_counter()-start}
    results = {arm:[] for arm in ARMS}
    for i,c in enumerate(cases):
        key = (c.document_id,c.question_id)
        focuses,cited,pools = plans[key]
        vectors = cache[c.document_id]
        start = perf_counter()
        relevance = {}
        for focus in focuses:
            q = emb.embed_query(focus)
            relevance[focus] = {pid:cosine_similarity(q,v) for pid,v in vectors.items()}
        rank_seconds = perf_counter()-start
        for arm in ARMS[i%3:]+ARMS[:i%3]:
            start = perf_counter()
            items = pools[arm]
            final, comparisons = focus_pack(items,vectors,relevance,cited)
            offset = len(llm.generation_metadata)
            answer,cites,error,calls,lengths = direct_with_titles(llm,c.question,final)
            elapsed = perf_counter()-start
            ids = [x.passage.passage_id for x in final]
            by_id = {x.passage.passage_id:x.passage for x in final}
            prior = old_rows[arm][key]
            evidence = {'retrieved':score_units(c,retrieved_units(items)),
                        'final':score_units(c,retrieved_units(final)),
                        'cited':score_units(c,source_units(s for pid in cites for s in by_id[pid].source_spans))}
            if evidence['retrieved'] != prior['evidence']['retrieved']:
                raise ValueError('Frozen pool evidence score mismatch')
            results[arm].append({'document_id':c.document_id,'question_id':c.question_id,'question':c.question,
                'prediction':answer,'error':error,'answer_f1':0.0 if error else max(answer_f1(answer,r.answer) for r in c.references),
                'evidence':evidence,'context_chars':len(serialize_evidence(final)),
                'final_passage_ids':ids,'cited_passage_ids':list(cites),'focus_queries':focuses,
                'recovered_sections':prior['recovered_sections'],'recovered_passage_ids':prior['recovered_passage_ids'],
                'recovered_in_final':sorted(set(ids)&set(prior['recovered_passage_ids'])),
                'previous_final_passage_ids':prior['final_passage_ids'],'previous_answer_f1':prior['answer_f1'],
                'previous_final_recall':prior['evidence']['final']['recall'],
                'similarity_evaluations':len(vectors)*len(focuses)+comparisons,
                'embedding_calls':len(focuses),'llm_calls':calls,'seconds':rank_seconds+elapsed,
                'prompt_chars_per_attempt':lengths,'generation_metadata':llm.generation_metadata[offset:],
                'final_evidence':[asdict(x) for x in final]})
            print(arm,c.question,'F1:',round(results[arm][-1]['answer_f1'],4),'recall:',evidence['final']['recall'],
                  'recovered retained:',len(results[arm][-1]['recovered_in_final']),flush=True)
    summary = {arm:summarize(rs) for arm,rs in results.items()}
    for arm,rs in results.items():
        summary[arm]['recovered_passages_retained'] = sum(len(r['recovered_in_final']) for r in rs)
        summary[arm]['questions_with_changed_context'] = sum(r['final_passage_ids']!=r['previous_final_passage_ids'] for r in rs)
    out = {'experiment':'frozen_b18_focus_aware_context_replay','source_sha256':sha(a.source),
           'ablation_sha256':sha(a.ablation),'models':{MODEL:MODEL_REV,EMBED:EMBED_REV},
           'dataset_sha256':previous['dataset_sha256'],'manifest_sha256':previous['manifest_sha256'],
           'configuration':{'context':asdict(CONFIG),'utility':'0.8 relevance - 0.2 redundancy + 0.03 prior citation bonus',
                            'answer_max_tokens':256,'temperature':0.0},'shared_embedding_precompute':precompute,
           'summary':summary,'results':results,'limitations':[
               'Replay only: all arms receive identical frozen model-generated focus queries and prior citation hints.',
               'No new evidence assessment, branch discovery or retrieval; prior decisions are frozen.',
               'Timing excludes prior retrieval, assessment, recovery and shared precompute; no end-to-end efficiency claim.',
               'Nine repeatedly used development questions; no held-out validation.',
               'Reference evidence only used in provenance checks and scoring; no gold in selection.',
               'Original unrestricted reference recall already saturated; tests context selection, not missing-branch recovery effectiveness.']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write(a.output,out)
    print(json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__':
    main()
