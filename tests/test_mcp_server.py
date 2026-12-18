"""Serveur MCP : outils exposés, validation des entrées, format des réponses.

Le RAG est remplacé par un faux : ces tests ne demandent ni Ollama, ni index, ni PDF (CI).
"""

import asyncio

import pytest
from mcp import Client

import mcp_server
from mini_rag import REFUSAL, Answer, Source

PASSAGE = Source(
    file_name="ansm-guide-bpf-2024.pdf", page="197", score=0.91, text="...", title="Guide BPF", domain="pharma"
)


class FakeRAG:
    def __init__(self):
        self.calls = []

    def retrieve(self, question, top_k=None, domain=None):
        self.calls.append(("retrieve", question, top_k, domain))
        return [PASSAGE] * top_k

    def ask(self, question, top_k=None, domain=None):
        self.calls.append(("ask", question, top_k, domain))
        answer = REFUSAL if "prix" in question else "Un an après la péremption."
        return Answer(question=question, answer=answer, sources=[PASSAGE])


@pytest.fixture
def fake_rag(monkeypatch):
    rag = FakeRAG()
    monkeypatch.setattr(mcp_server, "_rag", rag)
    return rag


def call(tool, args):
    async def run():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(tool, args)

    return asyncio.run(run())


def test_tools_exposed_read_only():
    async def run():
        async with Client(mcp_server.server) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in asyncio.run(run())}
    assert set(tools) == {"search_docs", "ask", "list_documents"}
    assert all(t.annotations.read_only_hint for t in tools.values())


def test_search_docs_returns_sourced_passages(fake_rag):
    r = call("search_docs", {"question": "dossiers de lot", "top_k": 2, "domain": "pharma"})
    assert not r.is_error
    passages = r.structured_content["passages"]
    assert len(passages) == 2
    assert passages[0]["document"] == "Guide BPF" and passages[0]["page"] == "197"
    assert fake_rag.calls == [("retrieve", "dossiers de lot", 2, "pharma")]


def test_ask_flags_refusal(fake_rag):
    ok = call("ask", {"question": "Combien de temps garder les dossiers de lot ?"}).structured_content
    refus = call("ask", {"question": "Quel est le prix d'un EHA 27 ?"}).structured_content
    assert not ok["refused"] and ok["sources"][0]["file_name"] == "ansm-guide-bpf-2024.pdf"
    assert refus["refused"]


@pytest.mark.parametrize(
    "args", [{"question": "ab"}, {"question": "pompe", "top_k": 50}, {"question": "pompe", "domain": "auto"}]
)
def test_invalid_arguments_rejected(fake_rag, args):
    assert call("search_docs", args).is_error
    assert fake_rag.calls == []


def test_list_documents_matches_sources_csv():
    docs = call("list_documents", {}).structured_content["result"]
    assert len(docs) == 12
    assert {d["domain"] for d in docs} == {"agro", "pharma"}
