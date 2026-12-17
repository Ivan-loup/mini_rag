"""Tests de la recherche hybride (sans Ollama ni modèle de reranking)."""

from llama_index.core.schema import NodeWithScore, TextNode

from mini_rag.retrieval import BM25Index, normalize_for_bm25, reciprocal_rank_fusion


def _n(node_id: str, text: str = "", **meta) -> TextNode:
    return TextNode(id_=node_id, text=text, metadata=meta)


def _ranking(*ids):
    return [NodeWithScore(node=_n(i), score=1.0) for i in ids]


def test_normalize_for_bm25():
    assert normalize_for_bm25("Pompe N°7 : Vérifier") == "pompe n 7 verifier"


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([_ranking("a", "b"), _ranking("c", "b", "d")])
    ids = [n.node.node_id for n in fused]
    # b, 2e dans les deux classements, passe devant a et c, 1ers d'un seul classement
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c", "d"}
    assert ids[-1] == "d"


def test_rrf_single_ranking_keeps_order():
    ids = [n.node.node_id for n in reciprocal_rank_fusion([_ranking("x", "y", "z")])]
    assert ids == ["x", "y", "z"]


def test_bm25_finds_exact_reference_and_filters_domain():
    nodes = [
        _n("eha", "Vérifier le sens de rotation de la pompe N°7 de l'EHA 18.", domain="agro"),
        _n("gea", "La pompe centrifuge GEA Hygia : garniture mécanique et rotor.", domain="agro"),
        _n("bpf", "Les dossiers de lot sont conservés un an après péremption.", domain="pharma"),
    ]
    index = BM25Index(nodes)
    top = index.search("pompe EHA N°7", k=2)
    assert top[0].node.node_id == "eha"
    assert [n.node.node_id for n in index.search("dossiers de lot", k=3, domain="agro")] == []
    assert index.search("dossiers de lot", k=3, domain="pharma")[0].node.node_id == "bpf"
