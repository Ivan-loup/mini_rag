"""
Interface Streamlit du mini-RAG.

Lancement :  streamlit run app.py
"""

import time

import streamlit as st

from mini_rag import RAG

st.set_page_config(page_title="Assistant documentaire agro & pharma", page_icon="🏭")


@st.cache_resource(show_spinner="Chargement de l'index (indexation des PDF la première fois)...")
def get_rag() -> RAG:
    rag = RAG()
    rag.build_index()
    return rag


def show_sources(sources: list[dict]) -> None:
    """Traçabilité : document, page et extrait de chaque source utilisée."""
    with st.expander(f"Sources utilisées ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['title']}** — page {s['page']} (score {s['score']})")
            st.caption(s["text"][:400] + "…")


rag = get_rag()
cfg = rag.config

st.title("🏭 Assistant documentaire — agroalimentaire & pharma")
recherche = "hybride (vecteurs + BM25)" if cfg.retrieval == "hybrid" else "vectorielle"
st.caption(
    f"100 % local · LLM {cfg.llm_model} · Embeddings {cfg.embed_model} · Recherche {recherche}"
    + (" + reranker" if cfg.reranker else "")
)

with st.sidebar:
    st.header("Index")
    st.write(f"Chunks indexés : **{rag.chunk_count()}**")
    top_k = st.slider("Extraits récupérés (top-k)", 1, 10, cfg.top_k)
    domain_label = st.radio("Domaine", ["Tous", "Agroalimentaire", "Pharma"], horizontal=True)
    domain = {"Agroalimentaire": "agro", "Pharma": "pharma"}.get(domain_label)
    if st.button("Réindexer les PDF"):
        with st.spinner("Réindexation..."):
            rag.build_index(rebuild=True)
        st.rerun()
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Historique : les sources sont conservées avec chaque réponse
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])
        if msg.get("latency"):
            st.caption(f"Réponse en {msg['latency']:.1f} s")

question = st.chat_input("Ex. : Quelle est la capacité du FJ 15 ? · Combien de temps conserver les dossiers de lot ?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la documentation..."):
            t0 = time.perf_counter()
            result = rag.ask(question, top_k=top_k, domain=domain)
            latency = time.perf_counter() - t0
        sources = [
            {
                "title": s.title or s.file_name,
                "page": s.page,
                "score": f"{s.score:.2f}" if s.score is not None else "n/a",
                "text": s.text,
            }
            for s in result.sources
        ]
        st.markdown(result.answer)
        show_sources(sources)
        st.caption(f"Réponse en {latency:.1f} s")

    st.session_state.messages.append(
        {"role": "assistant", "content": result.answer, "sources": sources, "latency": latency}
    )
