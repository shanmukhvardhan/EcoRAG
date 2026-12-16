from types import SimpleNamespace
import pytest
from ecorag.online.flat_retriever import FlatRetriever, chunk_units

class Tokenizer:
    def encode_ordinary(self,text): return list(text)

class Embed:
    def embed_documents(self,texts): return [[1,0] if t=='alpha' else [0,1] for t in texts]
    def embed_query(self,text): return [1,0]

def unit(text,id='u'):
    return SimpleNamespace(original_text=text,source_unit_id=id,section_path=['S'])

def test_offsets():
    text='alpha beta Unicode \u00e9 text'
    chunks=chunk_units('d',[unit(text)],Tokenizer(),7)
    for p in chunks:
        s=p.source_spans[0]
        assert p.original_text==text[s.char_start:s.char_end]
        assert len(p.original_text)<=7
    assert ''.join(p.original_text for p in chunks)==text

def test_top_k():
    chunks=chunk_units('d',[unit('beta','b'),unit('alpha','a'),unit('alpha','c')],Tokenizer(),10)
    r=FlatRetriever(chunks,Embed())
    assert [h.passage.original_text for h in r.retrieve('q',2)]==['alpha','alpha']
    assert r.retrieve('q',1)[0].passage==chunks[1]
    assert len(r.retrieve('q',9))==3
    with pytest.raises(ValueError): r.retrieve('q',0)

def test_invalid_budget():
    with pytest.raises(ValueError): chunk_units('d',[],Tokenizer(),0)
