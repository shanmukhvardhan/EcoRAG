"""Load official QASPER v0.3 documents and evaluation annotations."""

import json
from copy import deepcopy
from pathlib import Path


class QasperDatasetLoader:
    def __init__(self, path):
        self.path = Path(path)

        with self.path.open(encoding="utf-8") as file:
            self._documents = json.load(file)

        if not isinstance(self._documents, dict):
            raise ValueError("Expected QASPER document mapping.")

    def list_document_ids(self):
        return sorted(self._documents)

    def __len__(self):
        return len(self._documents)

    def get_document(self, document_id):
        """Return document content without evaluation labels."""

        record = self._documents[document_id]

        return deepcopy({
            "document_id": document_id,
            "title": record["title"],
            "abstract": record["abstract"],
            "full_text": record["full_text"],
            "figures_and_tables": record.get(
                "figures_and_tables", []
            ),
        })

    def get_questions(self, document_id):
        """Return questions without gold answers."""

        return [
            {
                "question_id": item["question_id"],
                "question": item["question"],
            }
            for item in self._documents[document_id]["qas"]
        ]

    def get_gold_annotations(self, document_id):
        """Evaluation-only annotations."""

        return deepcopy([
            {
                "question_id": item["question_id"],
                "answers": item["answers"],
            }
            for item in self._documents[document_id]["qas"]
        ])