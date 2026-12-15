from copy import deepcopy
from types import SimpleNamespace as NS
import pytest

from ecorag.core.schemas import NodeType
from ecorag.offline.hisem_artifacts import build_hisem_artifact


def fixture():
    def n(nid, parent, depth, title, path, children, kind, metadata=None):
        return NS(node_id=nid, parent_id=parent, depth=depth, local_title=title,
                  title_path=path, children_ids=children, node_type=kind, metadata=metadata or {})
    nodes = [n('root', None, 0, 'Paper', ['Paper'], ['sec'], NodeType.ROOT),
             n('sec', 'root', 1, 'Methods', ['Paper','Methods'], ['p0','sub'], NodeType.HEADING),
             n('p0', 'sec', 2, 'First', ['Paper','Methods','First'], [], NodeType.CONTENT_CHUNK, {'source_unit_id':'u0'}),
             n('sub', 'sec', 2, 'Results', ['Paper','Methods','Results'], ['p1','p2'], NodeType.HEADING),
             n('p1', 'sub', 3, 'Second', ['Paper','Methods','Results','Second'], [], NodeType.CONTENT_CHUNK, {'source_unit_id':'u1'}),
             n('p2', 'sub', 3, 'Third', ['Paper','Methods','Results','Third'], [], NodeType.CONTENT_CHUNK, {'source_unit_id':'u2'})]
    units = [NS(source_unit_id='u0', original_text='  20 epochs.\n', kind='paragraph'),
             NS(source_unit_id='u1', original_text='Accuracy 92%.', kind='paragraph'),
             NS(source_unit_id='u2', original_text='Loss 0.15. α', kind='paragraph'),
             NS(source_unit_id='blank', original_text='  ', kind='paragraph')]
    return NS(document=NS(root_id='root', document_id='qasper:test', content_hash='hash'),
              hierarchy=NS(nodes=nodes, block_to_leaf={'u0':'p0','u1':'p1','u2':'p2'}), source_units=units)


class FakeEnricher:
    def __init__(self):
        self._llm_call_count = 99
        self._retry_count = 99
        self.calls = []
    def _enrich_leaf_bounded(self, node, evidence):
        self._llm_call_count += 1
        self.calls.append(('local', node.node_id))
        return ' | '.join(p.original_text for p in evidence), ['fact']
    def _aggregate_bounded(self, node, children):
        self._llm_call_count += 1
        self.calls.append(('aggregate', node.node_id))
        return ' | '.join(c.summary for c in children), ['child fact']


def test_structure_collapses_paragraph_leaves_and_keeps_parent_content():
    source = fixture()
    before = deepcopy(source)
    a = build_hisem_artifact(source)
    assert set(a.nodes) == {'root','sec','sub'}
    assert a.nodes['root']['children'] == ['sec']
    assert a.nodes['sec']['children'] == ['sub']
    assert a.nodes['sub']['children'] == []
    assert '20 epochs.' in a.nodes['sec']['page_content']
    assert '20 epochs.' not in a.nodes['sub']['page_content']
    assert all(n['embedding'] == [] and n['knowledge_summary'] == '' for n in a.nodes.values())
    assert a.llm_calls == 0
    assert source == before


def test_exact_source_reconstruction():
    source = fixture()
    a = build_hisem_artifact(source)
    result = {s['source_unit_id']: a.nodes[nid]['page_content'][s['content_char_start']:s['content_char_end']]
              for nid, spans in a.source_map.items() for s in spans}
    assert result == {u.source_unit_id: u.original_text for u in source.source_units if u.original_text.strip()}


def test_local_and_child_summaries_and_postorder():
    e = FakeEnricher()
    a = build_hisem_artifact(fixture(), e)
    assert e.calls == [('local','sub'),('local','sec'),('aggregate','sec'),('aggregate','root')]
    assert a.llm_calls == 4 and a.retries == 0
    assert '20 epochs.' in a.nodes['sec']['knowledge_summary']
    assert '[Child synthesis]' in a.nodes['sec']['knowledge_summary']
    assert 'Accuracy 92%' in a.nodes['root']['knowledge_summary']
    assert a.nodes['sec']['metadata']['child_knowledge'][0]['title'] == 'Results'
    assert all(n['knowledge_summary'] and not n['embedding'] for n in a.nodes.values())


def test_duplicate_units_rejected():
    source = fixture()
    source.source_units.append(source.source_units[0])
    with pytest.raises(ValueError, match='Duplicate source unit'):
        build_hisem_artifact(source)


def test_wrong_source_owner_rejected():
    source = fixture()
    source.hierarchy.block_to_leaf['u0'] = 'p1'
    with pytest.raises(ValueError, match='mapping mismatch'):
        build_hisem_artifact(source)


def test_real_adapter_integration():
    from ecorag.benchmarks.qasper_adapter import QasperDocumentAdapter
    record = {'document_id':'test', 'title':'Paper', 'abstract':'Abstract text.',
              'full_text':[{'section_name':'Methods','paragraphs':['20 epochs.']},
                           {'section_name':'Methods:::Results','paragraphs':['Accuracy 92%.','Loss 0.15.']}],
              'figures_and_tables':[{'caption':'A result figure.'}]}
    adapted = QasperDocumentAdapter().adapt(record)
    a = build_hisem_artifact(adapted, FakeEnricher())
    assert len(a.nodes) == 5
    assert sum(len(s) for s in a.source_map.values()) == 5
    methods = next(n for n in a.nodes.values() if n['title'] == 'Methods')
    assert methods['children'] and '20 epochs.' in methods['page_content']
    assert 'Accuracy 92%' in methods['knowledge_summary']
