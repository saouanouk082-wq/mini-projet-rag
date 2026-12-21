"""Interface Streamlit : streamlit run app.py"""
import streamlit as st

from rag.config import Config
from rag.pipeline import Assistant

st.set_page_config(page_title="Assistant documentaire, université X", layout="centered")

EXEMPLES = ["Est-ce que je peux m'inscrire à l'université X en début octobre ?",
            "La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?",
            "Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?",
            "Quelle est la capitale de l'Australie ?"]


@st.cache_resource(show_spinner="Indexation du corpus")
def charger(llm, embeddings):
    return Assistant(Config(llm=llm, embeddings=embeddings))


def choix(titre, options, defaut, libelles):
    return st.selectbox(titre, options, index=options.index(defaut), format_func=libelles.get)


defaut = Config()
with st.sidebar:
    st.header("Réglages")
    llm = choix("Génération", ["ollama", "openai", "extractif"], defaut.llm,
                {"ollama": f"Ollama ({defaut.ollama_llm})", "openai": f"OpenAI ({defaut.openai_llm})",
                 "extractif": "Sans LLM (extraits)"})
    emb = choix("Embeddings", ["ollama", "huggingface", "openai", "lexical"], defaut.embeddings,
                {"ollama": f"Ollama ({defaut.ollama_embeddings})", "huggingface": "Hugging Face",
                 "openai": "OpenAI", "lexical": "Lexical (sans téléchargement)"})
    comparer = st.checkbox("Comparer avec le LLM seul", disabled=llm == "extractif")
    if llm == "extractif":
        st.caption("Sans LLM, l'assistant recopie les passages les plus proches. Il ne reformule pas.")

st.title("Assistant documentaire")
st.write("Réponses aux questions des étudiants de l'université X, à partir des documents officiels uniquement.")

try:
    assistant = charger(llm, emb)
except Exception as e:
    st.error(f"Impossible de charger le modèle : {e}")
    st.info("Vérifiez qu'Ollama est lancé, ou choisissez « Sans LLM » et « Lexical » dans les réglages.")
    st.stop()

exemple = st.pills("Exemples", EXEMPLES)
with st.form("question"):
    question = st.text_input("Votre question", value=exemple or "")
    envoyer = st.form_submit_button("Demander", type="primary")

if envoyer and question.strip():
    try:
        with st.spinner("Recherche dans les documents"):
            r = assistant.repondre(question)
            seul = assistant.llm_seul(question) if comparer and llm != "extractif" else None
    except Exception as e:
        st.error(f"La réponse n'a pas pu être générée : {e}")
        st.stop()

    st.subheader("Réponse")
    (st.success if r.disponible else st.warning)(r.texte)
    if r.motif_refus:
        st.caption(f"Motif : {r.motif_refus}.")

    if r.sources:
        st.subheader("Sources")
        for s in r.sources:
            with st.container(border=True):
                st.markdown(f"**[{s.numero}] {s.fichier}**, " + " et ".join(f"« {x} »" for x in s.sections))
                for e in s.extraits:
                    st.markdown(f"> {e}")
                st.caption(f"{s.document_id} · {s.titre} · version {s.version} · {s.date} · "
                           f"similarité {s.score:.2f} · {s.url}")
    if seul is not None:
        st.subheader("LLM seul, sans documents")
        st.info(seul)
    with st.expander("Passages récupérés"):
        for i, (p, score) in enumerate(r.recuperes, 1):
            st.markdown(f"**[{i}] {p.metadata['passage_id']}** · {p.metadata['fichier']} · similarité {score:.2f}")
            st.text(p.page_content)
