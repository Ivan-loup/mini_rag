"""Briques de recherche : BM25 (mots-clés), fusion de classements (RRF) et reranker.

Pourquoi les trois :
- La recherche vectorielle comprend le sens (« capacité » ~ « Kapazität ») mais confond
  facilement deux passages proches (« pompe N°7 » de l'EHA vs 200 pages de pompes GEA).
- BM25 compte les mots exacts (« EHA », « N°7 ») : précis sur les références, aveugle au sens.
- La fusion RRF combine les deux classements sans avoir à calibrer leurs scores.
- Le reranker (cross-encoder) relit chaque couple question/extrait en entier : plus lent,
  mais bien plus précis pour trier une vingtaine de candidats.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from llama_index.core.schema import BaseNode, MetadataMode, NodeWithScore


def normalize_for_bm25(text: str) -> str:
    """Minuscules, sans accents ; « N°7 » -> « n 7 » pour que la référence matche."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^\w]+", " ", text)


class BM25Index:
    """Index BM25 en mémoire sur les nœuds déjà stockés dans Chroma (quelques secondes)."""

    def __init__(self, nodes: Sequence[BaseNode], language: str = "french"):
        import bm25s
        import Stemmer

        self._bm25s = bm25s
        self._stemmer = Stemmer.Stemmer(language)
        self.nodes = list(nodes)
        # Le titre du document (métadonnée) est inclus : « GEA Hygia K », « EHA 18 »…
        corpus = [normalize_for_bm25(n.get_content(metadata_mode=MetadataMode.EMBED)) for n in self.nodes]
        self._retriever = bm25s.BM25()
        self._retriever.index(self._tokenize(corpus), show_progress=False)

    def _tokenize(self, texts):
        return self._bm25s.tokenize(texts, stopwords="fr", stemmer=self._stemmer, show_progress=False)

    def search(self, query: str, k: int, domain: str | None = None) -> list[NodeWithScore]:
        if not self.nodes:
            return []
        # On cherche plus large quand on filtre par domaine, puis on coupe.
        depth = min(len(self.nodes), k * 5 if domain else k)
        docs, scores = self._retriever.retrieve(
            self._tokenize([normalize_for_bm25(query)]), k=depth, show_progress=False
        )
        results = []
        for idx, score in zip(docs[0], scores[0], strict=True):
            node = self.nodes[int(idx)]
            if score <= 0 or (domain and node.metadata.get("domain") != domain):
                continue
            results.append(NodeWithScore(node=node, score=float(score)))
            if len(results) == k:
                break
        return results


def reciprocal_rank_fusion(rankings: Sequence[Sequence[NodeWithScore]], k: int = 60) -> list[NodeWithScore]:
    """RRF : score = somme de 1 / (k + rang) sur chaque classement.

    Insensible à l'échelle des scores (cosinus vs BM25), d'où son usage standard
    pour la recherche hybride. k = 60 est la valeur de l'article d'origine (Cormack 2009).
    """
    fused: dict[str, float] = {}
    nodes: dict[str, NodeWithScore] = {}
    for ranking in rankings:
        for rank, nws in enumerate(ranking, start=1):
            node_id = nws.node.node_id
            fused[node_id] = fused.get(node_id, 0.0) + 1.0 / (k + rank)
            nodes.setdefault(node_id, nws)
    order = sorted(fused, key=fused.get, reverse=True)
    return [NodeWithScore(node=nodes[i].node, score=fused[i]) for i in order]


class Reranker:
    """Cross-encoder multilingue (bge-reranker-v2-m3 par défaut), chargé à la première utilisation."""

    def __init__(self, model_name: str, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self._model = None

    def rerank(self, query: str, candidates: Sequence[NodeWithScore], top_k: int) -> list[NodeWithScore]:
        if not candidates:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        pairs = [(query, c.node.get_content(metadata_mode=MetadataMode.EMBED)) for c in candidates]
        scores = self._model.predict(pairs, batch_size=8, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: float(x[1]), reverse=True)
        return [NodeWithScore(node=c.node, score=float(s)) for c, s in ranked[:top_k]]
