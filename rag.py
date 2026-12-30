"""Policy knowledge base: chunking, embeddings with an on-disk cache, and cosine search."""
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger("ticketpilot")
ROOT = Path(__file__).resolve().parent
POLICY_DIR = ROOT / "policies"
CACHE_PATH = ROOT / ".cache" / "embeddings.json"


# ------------------------------------------------------------------ chunking
def chunk_text(text: str, max_words: int = 80, overlap: int = 15) -> list:
    """Split text into chunks of at most `max_words` words.

    Paragraphs (blank-line separated) are kept whole and merged while they fit. A paragraph
    longer than max_words is cut into overlapping windows so no rule is lost at a boundary.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], []

    def flush():
        nonlocal current
        if current:
            chunks.append(" ".join(current))
            current = []

    for para in paragraphs:
        words = para.split()
        if len(words) > max_words:
            flush()
            step = max_words - overlap
            for start in range(0, len(words), step):
                chunks.append(" ".join(words[start:start + max_words]))
                if start + max_words >= len(words):
                    break
            continue
        if len(current) + len(words) > max_words:
            flush()
        current.extend(words)
    flush()
    return chunks


# --------------------------------------------------------------- embedders
def _normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "it",
             "this", "that", "with", "as", "by", "at", "from", "your", "you", "we", "if", "not",
             "no", "can", "will", "must", "may", "any", "all", "has", "have", "was", "were",
             "their", "they", "them", "than", "then", "so", "do", "does", "how", "what", "when",
             "which", "who", "my", "me", "i", "our", "us", "its", "also", "only", "once"}


class HashEmbedder:
    """Dependency-free fallback: hashed character n-grams, L2-normalised.

    It matches on word shapes (so 'charge', 'charged' and 'charges' are similar) but it does NOT
    understand meaning: 'money back' will not match 'refund'. Use the 'local' backend for that.
    """
    name = "hash-char4-512"
    dim = 512

    def _vector(self, text: str):
        vec = [0.0] * self.dim
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
        grams = Counter()
        for word in words:
            padded = f"^{word}$"
            if len(padded) <= 4:
                grams[padded] += 1
            else:
                for i in range(len(padded) - 3):
                    grams[padded[i:i + 4]] += 1
        for gram, count in grams.items():
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
            sign = 1.0 if (h >> 64) & 1 else -1.0
            vec[h % self.dim] += sign * (1 + math.log(count))
        return _normalize(vec)

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class LocalEmbedder:
    """Real semantic embeddings that run on your own machine (no API key, no rate limits)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("EMBEDDING_BACKEND=local needs fastembed: pip install fastembed") from exc
        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model_name=model)

    def embed_documents(self, texts):
        return [_normalize([float(x) for x in v]) for v in self._model.embed(list(texts))]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def make_embedder(name: str = None):
    name = (name or os.getenv("EMBEDDING_BACKEND", "hash")).lower()
    if name == "hash":
        return HashEmbedder()
    if name == "local":
        return LocalEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{name}' (use 'hash' or 'local')")


# ------------------------------------------------------------------- index
class PolicyIndex:
    def __init__(self, embedder, policy_dir=POLICY_DIR, cache_path=CACHE_PATH, max_words=80, overlap=15):
        self.embedder = embedder
        self.policy_dir = Path(policy_dir)
        self.cache_path = Path(cache_path)
        self.max_words, self.overlap = max_words, overlap
        self.chunks = []
        self.stats = {"chunks": 0, "embedded": 0, "from_cache": 0}

    def _load_chunks(self):
        files = sorted(self.policy_dir.glob("*.txt"))
        if not files:
            raise FileNotFoundError(
                f"No .txt policy files found in {self.policy_dir}. Create a 'policies' folder next to "
                "rag.py and copy the policy files into it.")
        chunks = []
        for path in files:
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            if not lines:
                continue
            title, body = lines[0].strip(), "\n".join(lines[1:])
            for i, piece in enumerate(chunk_text(body, self.max_words, self.overlap), start=1):
                chunks.append({"id": f"{path.name}#{i}", "source": path.name,
                               "text": f"{title}. {piece}"})
        return chunks

    def _key(self, text: str) -> str:
        # Include the embedder name: vectors from different models must never be mixed.
        return hashlib.sha256(f"{self.embedder.name}\n{text}".encode("utf-8")).hexdigest()

    def _read_cache(self) -> dict:
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def build(self):
        chunks = self._load_chunks()
        cache = self._read_cache()
        missing = [c for c in chunks if self._key(c["text"]) not in cache]
        if missing:  # one batched call for everything that is not cached yet
            vectors = self.embedder.embed_documents([c["text"] for c in missing])
            for chunk, vec in zip(missing, vectors):
                cache[self._key(chunk["text"])] = [round(x, 6) for x in vec]
        for chunk in chunks:
            chunk["vector"] = cache[self._key(chunk["text"])]
        used = {self._key(c["text"]) for c in chunks}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v for k, v in cache.items() if k in used}), encoding="utf-8")
        tmp.replace(self.cache_path)
        self.chunks = chunks
        self.stats = {"chunks": len(chunks), "embedded": len(missing),
                      "from_cache": len(chunks) - len(missing)}
        return self

    def search(self, query: str, top_k: int = 3) -> list:
        qvec = self.embedder.embed_query(query)
        scored = [(sum(a * b for a, b in zip(qvec, c["vector"])), c) for c in self.chunks]
        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        return [{"id": c["id"], "score": round(score, 3), "text": c["text"]}
                for score, c in scored[:top_k]]


_INDEX = None


def get_index() -> PolicyIndex:
    """Build the index the first time it is needed (cached vectors are reused)."""
    global _INDEX
    if _INDEX is None:
        _INDEX = PolicyIndex(make_embedder()).build()
        s = _INDEX.stats
        logger.info(f"[rag] {_INDEX.embedder.name}: {s['chunks']} chunks, "
                    f"{s['embedded']} embedded now, {s['from_cache']} loaded from cache")
    return _INDEX


def set_index(index) -> None:
    global _INDEX
    _INDEX = index


def reset_index() -> None:
    set_index(None)