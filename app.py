"""
Interface Streamlit du mini-RAG.

Lancement :  streamlit run app.py
"""

import streamlit as st

from mini_rag import RAG


@st.cache_resource(show_spinner="Chargement de l'index (indexation des PDF la première fois)...")
def get_rag() -> RAG:
    rag = RAG()
    rag.build_index()
    return rag


rag = get_rag()
cfg = rag.config

st.set_page_config(page_title="Assistant technique agro", page_icon="🏭")
st.title("🏭 Assistant technique — machines & procédés")
recherche = "hybride (vecteurs + BM25)" if cfg.retrieval == "hybrid" else "vectorielle"
st.caption(
    f"LLM local : {cfg.llm_model} · Embeddings : {cfg.embed_model} · Recherche {recherche}"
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

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ex. : Quelle est la capacité du FJ 15 ? · Quels sont les grades de salle propre ?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans la documentation..."):
            result = rag.ask(question, top_k=top_k, domain=domain)
        st.markdown(result.answer)

        # Traçabilité : affichage des sources utilisées
        with st.expander("Sources utilisées"):
            for s in result.sources:
                score = f"{s.score:.2f}" if s.score is not None else "n/a"
                st.markdown(f"**{s.title or s.file_name}** — page {s.page} (score {score})")
                st.caption(s.text[:400] + "…")

    st.session_state.messages.append({"role": "assistant", "content": result.answer})
