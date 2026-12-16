"""Exact cosine retrieval over original text, without hierarchy traversal."""
from dataclasses import dataclass
from ecorag.core.schemas import Passage, BenchmarkSourceSpan
from ecorag.online.similarity import cosine_similarity


def chunk_units(document_id, units, tokenizer, max_tokens=100):
    """Split within source units, preserving exact Unicode character offsets."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    result = []
    for unit in units:
        text = unit.original_text
        start = 0
        while start < len(text):
            # Find a fitting prefix; measure actual tokens, never decode partial UTF-8.
            end = min(len(text), start + max_tokens * 4)
            while len(tokenizer.encode_ordinary(text[start:end])) > max_tokens:
                end = start + (end-start)//2
                if end == start:
                    raise ValueError('Token budget cannot fit one character')
            if end < len(text):
                boundary = text.rfind(' ', start, end)
                if boundary > start + (end-start)//2:
                    end = boundary + 1
            raw = text[start:end]
            if raw.strip():
                pid = f'{unit.source_unit_id}::flat::{start}'
                result.append(Passage(pid, document_id, pid, raw, list(unit.section_path),
                    [BenchmarkSourceSpan(unit.source_unit_id,start,end)],len(result)))
            start = end
    return result


@dataclass(frozen=True)
class FlatHit:
    passage: Passage
    score: float


class FlatRetriever:
    def __init__(self, passages, embedding_model):
        self.passages = tuple(passages)
        self.embedding_model = embedding_model
        if len({p.passage_id for p in self.passages}) != len(self.passages):
            raise ValueError('Duplicate passage IDs')
        self.vectors = embedding_model.embed_documents([p.original_text for p in self.passages])
        if len(self.vectors) != len(self.passages):
            raise ValueError('Embedding count mismatch')

    def retrieve(self, question, top_k=6):
        if type(top_k) is not int or top_k < 1:
            raise ValueError('top_k must be positive')
        query = self.embedding_model.embed_query(question)
        hits = [FlatHit(p, cosine_similarity(query,v)) for p,v in zip(self.passages,self.vectors)]
        return sorted(hits,key=lambda h:(-h.score,h.passage.order_index,h.passage.passage_id))[:top_k]
