import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent
import rag
from rag import HashEmbedder, PolicyIndex, chunk_text
from run_tickets import summarise
from tools import run_tool, search_policy_docs
from triage import triage_ticket

POLICY_TICKETS = json.loads((ROOT / "policy_tickets.json").read_text())


# ---------- helpers ----------
class CountingEmbedder(HashEmbedder):
    def __init__(self, name="hash-char4-512"):
        self.name, self.docs_embedded = name, 0

    def embed_documents(self, texts):
        self.docs_embedded += len(texts)
        return super().embed_documents(texts)


def _call(call_id, name, args):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _reply(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: self.replies.pop(0)))


@pytest.fixture
def index(tmp_path):
    idx = PolicyIndex(HashEmbedder(), cache_path=tmp_path / "cache.json").build()
    rag.set_index(idx)
    yield idx
    rag.reset_index()


# ---------- chunk_text ----------
def test_chunk_text_empty_and_short():
    assert chunk_text("") == [] and chunk_text("   \n\n  ") == []
    assert chunk_text("one short paragraph") == ["one short paragraph"]


def test_chunk_text_merges_small_paragraphs_up_to_limit():
    text = "\n\n".join(["alpha beta gamma delta"] * 5)  # 4 words each
    chunks = chunk_text(text, max_words=10, overlap=2)
    assert all(len(c.split()) <= 10 for c in chunks)
    assert len(chunks) == 3 and "".join(chunks).count("alpha") == 5


def test_chunk_text_splits_long_paragraph_with_overlap_and_loses_nothing():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_text(" ".join(words), max_words=20, overlap=5)
    assert all(len(c.split()) <= 20 for c in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]  # overlap
    covered = {w for c in chunks for w in c.split()}
    assert covered == set(words)


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", max_words=5, overlap=5)


# ---------- embedder ----------
def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder()
    a, b = e.embed_query("refund within 30 days"), e.embed_query("refund within 30 days")
    assert a == b and abs(sum(x * x for x in a) - 1.0) < 1e-6


def test_hash_embedder_prefers_related_text():
    e = HashEmbedder()
    q = e.embed_query("charged twice")
    related, unrelated = e.embed_query("duplicate charges on the card"), e.embed_query("express delivery time")
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(q, related) > dot(q, unrelated)


# ---------- index, cache and search ----------
def test_real_policy_files_exist_and_are_chunked_sensibly(index):
    files = sorted(p.name for p in rag.POLICY_DIR.glob("*.txt"))
    assert 4 <= len(files) <= 6
    assert {c["source"] for c in index.chunks} == set(files)
    assert all(len(c["text"].split()) <= 100 for c in index.chunks)


def test_second_build_uses_the_cache_and_embeds_nothing(tmp_path):
    cache = tmp_path / "cache.json"
    first = CountingEmbedder()
    idx1 = PolicyIndex(first, cache_path=cache).build()
    assert idx1.stats["embedded"] == idx1.stats["chunks"] > 0
    second = CountingEmbedder()
    idx2 = PolicyIndex(second, cache_path=cache).build()
    assert second.docs_embedded == 0 and idx2.stats["from_cache"] == idx2.stats["chunks"]
    assert idx2.chunks[0]["vector"] == idx1.chunks[0]["vector"]


def test_changing_one_document_only_reembeds_changed_chunks(tmp_path):
    policies = tmp_path / "policies"
    shutil.copytree(rag.POLICY_DIR, policies)
    cache = tmp_path / "cache.json"
    PolicyIndex(CountingEmbedder(), policy_dir=policies, cache_path=cache).build()
    (policies / "account_policy.txt").write_text(
        "Account Policy\n\n1. Email changes. Changed rule text for this test.", encoding="utf-8")
    emb = CountingEmbedder()
    idx = PolicyIndex(emb, policy_dir=policies, cache_path=cache).build()
    assert 1 <= emb.docs_embedded < idx.stats["chunks"]


def test_cache_is_keyed_by_embedder_name(tmp_path):
    cache = tmp_path / "cache.json"
    PolicyIndex(CountingEmbedder("model-a"), cache_path=cache).build()
    other = CountingEmbedder("model-b")
    idx = PolicyIndex(other, cache_path=cache).build()
    assert other.docs_embedded == idx.stats["chunks"]  # different model: nothing reused


def test_corrupt_cache_is_ignored(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text("{not json", encoding="utf-8")
    assert PolicyIndex(HashEmbedder(), cache_path=cache).build().stats["embedded"] > 0


def test_search_returns_sorted_top_k(index):
    res = index.search("refund window for delivered orders", top_k=3)
    assert len(res) == 3 and res[0]["id"].startswith("refund_policy.txt")
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)
    assert len(index.search("refund", top_k=1)) == 1


@pytest.mark.parametrize("query,source", [
    ("refund window for delivered orders", "refund_policy.txt"),
    ("duplicate charge two charges", "billing_policy.txt"),
    ("out for delivery not arrived", "shipping_policy.txt"),
    ("change email address", "account_policy.txt"),
])
def test_search_finds_the_right_document_first(index, query, source):
    assert index.search(query, top_k=1)[0]["id"].startswith(source)


def test_expected_source_is_in_top_3_for_every_policy_ticket(index):
    for t in POLICY_TICKETS:
        if t["expected_source"]:
            top = index.search(t["subject"] + " " + t["body"], top_k=3)
            assert any(r["id"].startswith(t["expected_source"]) for r in top), t["id"]


def test_policy_tickets_are_well_formed():
    assert len(POLICY_TICKETS) >= 8
    assert any(t["expect_cannot_confirm"] for t in POLICY_TICKETS)  # uncovered-topic tickets exist
    for t in POLICY_TICKETS:
        assert t["expect_cannot_confirm"] == (t["expected_source"] is None)


# ---------- the search_policy_docs tool ----------
def test_tool_returns_results(index):
    out = search_policy_docs("refund timing", top_k=2)
    assert out["found"] and len(out["results"]) == 2 and {"id", "score", "text"} <= set(out["results"][0])


def test_tool_clamps_top_k_and_rejects_empty_query(index):
    assert len(search_policy_docs("refund", top_k=99)["results"]) == 5
    assert search_policy_docs("   ")["found"] is False


def test_tool_argument_validation():
    assert "must be an integer" in run_tool("search_policy_docs", '{"query": "x", "top_k": "3"}')["error"]
    assert "must be an integer" in run_tool("search_policy_docs", '{"query": "x", "top_k": true}')["error"]
    assert "missing required" in run_tool("search_policy_docs", '{"top_k": 2}')["error"]
    assert "unexpected field" in run_tool("search_policy_docs", '{"query": "x", "k": 2}')["error"]


def test_tool_through_run_tool(index):
    assert run_tool("search_policy_docs", '{"query": "refund window"}')["found"] is True


# ---------- logging helper ----------
def test_log_view_is_compact(index):
    out = search_policy_docs("refund window")
    line = agent._log_view("search_policy_docs", out)
    assert line.startswith("retrieved:") and "refund_policy.txt#" in line and "\n" not in line
    assert agent._log_view("lookup_customer", {"a": 1}) == "{'a': 1}"


# ---------- triage with retrieval (fake model, real index) ----------
def test_ticket_with_retrieval_cites_retrieved_chunks(index):
    ticket = next(t for t in POLICY_TICKETS if t["id"] == "P01")
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "search_policy_docs", {"query": "refund window for delivered orders"})]),
        _reply(content=json.dumps({"category": "billing", "sources": ["refund_policy.txt#2"],
                                   "reply": "Refunds are available within 30 days of delivery.",
                                   "cannot_confirm": False})),
    ])
    r = triage_ticket(ticket, client=client)
    assert r["retrieved"] and r["sources"] == ["refund_policy.txt#2"]
    assert r["unretrieved_citations"] == [] and r["source_correct"] is True
    assert r["cannot_confirm_correct"] is True


def test_fabricated_citation_is_detected(index):
    ticket = next(t for t in POLICY_TICKETS if t["id"] == "P01")
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "search_policy_docs", {"query": "refund window"})]),
        _reply(content='{"category": "billing", "reply": "x", "sources": ["warranty_policy.txt#1"]}'),
    ])
    r = triage_ticket(ticket, client=client)
    assert r["unretrieved_citations"] == ["warranty_policy.txt#1"] and r["source_correct"] is False


def test_cannot_confirm_for_a_policy_that_does_not_exist(index):
    ticket = next(t for t in POLICY_TICKETS if t["id"] == "P09")  # price matching: not in any doc
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "search_policy_docs", {"query": "price matching"})]),
        _reply(content='{"category": "other", "sources": [], "cannot_confirm": true, '
                       '"reply": "I cannot confirm our price matching policy; a human agent will follow up."}'),
    ])
    r = triage_ticket(ticket, client=client)
    assert r["cannot_confirm"] is True and r["cannot_confirm_correct"] is True and r["source_correct"] is None


def test_cannot_confirm_as_string_and_bad_sources_shape(index):
    ticket = {"id": "N1", "subject": "Hello", "body": "Hello there", "customer_email": "a@b.c",
              "order_id": None, "expected_category": "billing"}  # not a policy question: no search nudge
    r = triage_ticket(ticket, client=FakeClient([
        _reply(content='{"category": "billing", "reply": "x", "sources": "refund_policy.txt#1", "cannot_confirm": "true"}')]))
    assert r["cannot_confirm"] is True and r["sources"] == ["refund_policy.txt#1"]
    r = triage_ticket(ticket, client=FakeClient([
        _reply(content='{"category": "billing", "reply": "x", "sources": 7}')]))
    assert r["sources"] == []


# ---------- summary metrics ----------
def test_summary_includes_retrieval_metrics():
    base = {"correct": True, "tools_called": [], "hit_cap": False, "escalated": False, "expected": "x", "category": "x"}
    results = [
        {**base, "retrieved": True, "source_correct": True, "cannot_confirm_correct": True, "unretrieved_citations": [], "id": "A"},
        {**base, "retrieved": True, "source_correct": False, "cannot_confirm_correct": True, "unretrieved_citations": ["z#1"], "id": "B"},
        {**base, "retrieved": False, "source_correct": None, "cannot_confirm_correct": False, "unretrieved_citations": [], "id": "C"},
    ]
    s = summarise(results)
    assert s["tickets_using_retrieval"] == 2 and s["citation_accuracy"] == 0.5
    assert s["cannot_confirm_accuracy"] == round(2 / 3, 3) and s["unretrieved_citations"] == 1
    assert s["wrong_citation"] == ["B"] and s["wrong_cannot_confirm"] == ["C"]


def test_missing_or_empty_policy_folder_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError, match="policies"):
        PolicyIndex(HashEmbedder(), policy_dir=tmp_path / "nope", cache_path=tmp_path / "c.json").build()
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        PolicyIndex(HashEmbedder(), policy_dir=tmp_path / "empty", cache_path=tmp_path / "c.json").build()
