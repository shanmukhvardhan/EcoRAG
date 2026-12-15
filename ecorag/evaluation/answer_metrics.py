"""Token overlap scoring aligned with QASPER's published evaluator."""
import re
import string
from collections import Counter

def normalize_answer(text: str) -> str:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

def answer_f1(prediction: str, reference: str) -> float:
    p, g = normalize_answer(prediction).split(), normalize_answer(reference).split()
    overlap = sum((Counter(p) & Counter(g)).values())
    return 2 * overlap / (len(p) + len(g)) if overlap else 0.0
