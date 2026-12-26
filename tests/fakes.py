"""In-memory stand-ins for OpenSearch and Azure, so the tests run offline and in CI."""

from app.llm import ChatResult


class FakeEmbedder:
    """Bag-of-letters vectors: crude, deterministic and good enough to test the plumbing."""

    dim = 26

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for ch in text.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_texts(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeStore:
    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.created = False

    def ensure_index(self, recreate: bool = False):
        self.created = True

    def delete_document(self, doc_id):
        self.docs = {k: v for k, v in self.docs.items() if v["doc_id"] != doc_id}

    def index_chunks(self, docs):
        for d in docs:
            self.docs[d["chunk_id"]] = d

    def ping(self):
        return True

    def count(self):
        return len(self.docs)

    def section_chunks(self, section_id):
        found = [d for d in self.docs.values() if d["section_id"] == section_id]
        return sorted(found, key=lambda d: (d["doc_id"], d["chunk_index"]))

    def transition_chunks(self, program):
        words = ("übergangs", "transitional")
        return [
            d for d in self.docs.values()
            if d.get("program") == program and any(w in d["section_title"].lower() for w in words)
        ]

    def programs(self):
        return sorted({d["program"] for d in self.docs.values() if d.get("program")})

    def _visible(self, program, doc_ids):
        for d in self.docs.values():
            if program and d.get("program") != program:
                continue
            if doc_ids and d["doc_id"] not in doc_ids:
                continue
            yield d

    def bm25(self, query, size, variant="de", program=None, doc_ids=None):
        terms = {t.lower().strip("?.,") for t in query.split() if len(t) > 3}
        scored = []
        for d in self._visible(program, doc_ids):
            text = d["text"].lower()
            score = sum(text.count(t) for t in terms)
            if score:
                scored.append({**d, "score": float(score)})
        scored.sort(key=lambda d: (-d["score"], d["chunk_id"]))
        return scored[:size]

    def knn(self, vector, size, program=None, doc_ids=None):
        scored = []
        for d in self._visible(program, doc_ids):
            score = sum(a * b for a, b in zip(vector, d["embedding"], strict=False))
            scored.append({**d, "score": score})
        scored.sort(key=lambda d: (-d["score"], d["chunk_id"]))
        return scored[:size]


class FakeChat:
    def __init__(self, reply: str = "Nicht bestandene Modulprüfungen können zweimal wiederholt werden [1]."):
        self.reply = reply
        self.calls: list[list[dict]] = []

    def complete(self, messages):
        self.calls.append(messages)
        return ChatResult(self.reply, prompt_tokens=100, completion_tokens=20)
