"""Interface Streamlit : streamlit run app.py"""
import base64
import math
import re
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from rag.config import Config
from rag.corpus import lire_texte, sections
from rag.pipeline import Assistant

DOSSIER = Path(__file__).parent / "interface"

# Une porte de la façade par thème : icône et questions proposées.
PORTES = {
    "Inscriptions": ("edit_document", ["Est-ce que je peux m'inscrire à l'université X en début octobre ?",
                                       "Sur quelle plateforme se fait l'inscription administrative ?",
                                       "Dans quels cas peut-on demander une dérogation ?"]),
    "Examens": ("history_edu", ["Quand a lieu la session de rattrapage ?",
                                "Que se passe-t-il si je suis absent à un examen sans justificatif ?",
                                "Quelle est la part de l'évaluation continue dans la note finale ?"]),
    "Bourses": ("payments", ["Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?",
                             "Quels documents faut-il pour demander une bourse sociale ?",
                             "Comment demander une aide d'urgence ?"]),
    "Numérique": ("wifi", ["Que faire si j'ai perdu l'accès à mon compte étudiant ?",
                           "Combien d'appareils peuvent se connecter au Wi-Fi ?",
                           "L'université peut-elle me demander mon mot de passe par courriel ?"]),
    "Stages": ("work", ["Quelle est la durée minimale d'un stage de licence ?",
                        "Qui doit signer la convention de stage ?",
                        "Quand faut-il déposer le rapport de stage ?"]),
    "Bibliothèque": ("local_library", ["La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?",
                                       "Puis-je emprunter 12 livres à la bibliothèque ?",
                                       "Quelle suspension d'emprunt en cas de retard ?"]),
    "Vie étudiante": ("restaurant", ["Quel est le tarif du restaurant universitaire ?",
                                     "L'accès aux installations sportives est-il gratuit ?",
                                     "L'université garantit-elle un logement ?"]),
}


def html(contenu):
    st.html(contenu)


def style(compact):
    """Charge le CSS. La façade est réduite dès qu'une porte ou une réponse est ouverte."""
    image = base64.b64encode((DOSSIER / "campus.svg").read_bytes()).decode()
    css = (DOSSIER / "style.css").read_text(encoding="utf-8")
    html("<style>" + css.replace("CAMPUS", f"data:image/svg+xml;base64,{image}")
         + ((DOSSIER / "compact.css").read_text(encoding="utf-8") if compact else "") + "</style>")


def toit():
    """Le toit de l'université, avec une horloge à l'heure actuelle."""
    t = datetime.now()

    def aiguille(angle, longueur, epaisseur):
        x, y = 500 + longueur * math.sin(angle), 62 - longueur * math.cos(angle)
        return f'<line x1="500" y1="62" x2="{x:.1f}" y2="{y:.1f}" stroke="#12352B" stroke-width="{epaisseur}" stroke-linecap="round"/>'
    minutes = 2 * math.pi * t.minute / 60
    heures = 2 * math.pi * (t.hour % 12 + t.minute / 60) / 12
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 118">
      <path d="M270 104 L500 4 L730 104 Z" fill="#FFFFFF"/><path d="M270 104 L500 4 L730 104" fill="none" stroke="#1F5B4A" stroke-width="9" stroke-linejoin="round"/>
      <circle cx="500" cy="62" r="27" fill="#FDEBB3" stroke="#1F5B4A" stroke-width="5"/>{aiguille(heures, 11, 4)}{aiguille(minutes, 18, 3)}
      <rect x="0" y="100" width="1000" height="18" fill="#1F5B4A"/></svg>"""
    image = base64.b64encode(svg.encode()).decode()
    return f'<img class="toit" alt="" src="data:image/svg+xml;base64,{image}">'


@st.cache_resource(show_spinner="Lecture des documents")
def charger(llm, embeddings):
    return Assistant(Config(llm=llm, embeddings=embeddings))


def ouvrir(porte):
    st.session_state.porte = None if st.session_state.get("porte") == porte else porte
    st.session_state.pop("resultat", None)


def poser(question):
    st.session_state.saisie = question
    st.session_state.a_traiter = question


def envoyer():
    if st.session_state.saisie.strip():
        st.session_state.a_traiter = st.session_state.saisie


def mode_sans_llm():
    st.session_state.llm, st.session_state.embeddings = "extractif", "lexical"


def feuille(source):
    """Affiche le document entier et surligne les sections utilisées."""
    texte = lire_texte(Path(Config().corpus) / "documents" / source.fichier)
    corps = ""
    for titre, contenu in sections(texte):
        if titre in source.sections:
            corps += f"<h4>{escape(titre)}</h4><p><mark>{escape(contenu)}</mark></p>"
        else:
            corps += f'<h4 class="autre">{escape(titre)}</h4><p class="autre">{escape(contenu)}</p>'
    date = datetime.strptime(source.date, "%Y-%m-%d").strftime("%d/%m/%Y")
    html(f'<div class="feuille" tabindex="0"><h3>{escape(source.titre)}</h3>'
         f'<p class="version">{escape(source.fichier)}, version {escape(source.version)}, publié le {date}</p>{corps}</div>')


def afficher(r, seul):
    question = f'<p class="question">{escape(r.question)}</p>'
    if not r.disponible:
        html(f'<div class="refus">{question}<p class="texte-reponse">{escape(r.texte)}</p>'
             "<p>Reformulez la question ou choisissez une porte pour voir les sujets traités.</p>"
             f"<p class='question'>Motif : {escape(r.motif_refus)}.</p></div>")
    else:
        gauche, droite = st.columns([5, 6], gap="large")
        with gauche:
            texte = re.sub(r"\s*\[(\d+(?:\s*[,;]\s*\d+)*)\]", r"<sup>\1</sup>", escape(r.texte))
            origines = "".join(
                f"<li><b>{s.numero}</b>{escape(s.titre)}<small>{escape(', '.join(s.sections))} "
                f"({escape(s.fichier)}, similarité {s.score:.2f})</small></li>" for s in r.sources)
            html(f'{question}<p class="texte-reponse">{texte}</p><ul class="origines">{origines}</ul>')
        with droite:
            if len(r.sources) == 1:
                feuille(r.sources[0])
            else:
                for onglet, s in zip(st.tabs([f"{s.numero}. {s.titre}" for s in r.sources]), r.sources):
                    with onglet:
                        feuille(s)
    if seul is not None:
        html(f'<div class="seul"><h3>Réponse du même LLM, sans les documents</h3><p>{escape(seul)}</p></div>')
    with st.expander("Passages comparés à la question"):
        for i, (p, score) in enumerate(r.recuperes, 1):
            st.markdown(f"**{i}. {p.metadata['titre']}** (similarité {score:.2f})")
            st.text(p.page_content)


st.set_page_config(page_title="Université X, vos questions", page_icon=":material/account_balance:",
                   layout="wide", initial_sidebar_state="collapsed")
style(any(st.session_state.get(cle) for cle in ("porte", "resultat", "a_traiter")))
defaut = Config()
etat = st.session_state
etat.setdefault("llm", defaut.llm)
etat.setdefault("embeddings", defaut.embeddings)

with st.sidebar:
    st.header("Réglages")
    st.selectbox("Rédaction des réponses", ["ollama", "openai", "extractif"], key="llm", format_func={
        "ollama": f"Ollama ({defaut.ollama_llm})", "openai": f"OpenAI ({defaut.openai_llm})",
        "extractif": "Sans LLM (extraits)"}.get)
    st.selectbox("Recherche dans les documents", ["ollama", "huggingface", "openai", "lexical"], key="embeddings",
                 format_func={"ollama": f"Ollama ({defaut.ollama_embeddings})", "huggingface": "Hugging Face",
                              "openai": "OpenAI", "lexical": "Lexicale (sans téléchargement)"}.get)

with st.container(key="campus"):
    html('<div class="accueil"><h1>Une question sur l\'université X ?</h1>'
         "<p>Poussez une porte ou écrivez votre question. Les réponses viennent uniquement des documents officiels.</p></div>"
         + toit())
    with st.container(key="facade"):
        for i, (colonne, (nom, (icone, _))) in enumerate(zip(st.columns(len(PORTES)), PORTES.items())):
            colonne.button(nom, icon=f":material/{icone}:", key=f"porte_{i}", on_click=ouvrir, args=(nom,),
                           type="primary" if etat.get("porte") == nom else "secondary", width="stretch")
    html('<div class="marches"></div>')

with st.container(key="accueil_question"):
    with st.form("question", border=False):
        champ, bouton = st.columns([5, 1], gap="small")
        champ.text_input("Votre question", key="saisie", label_visibility="collapsed",
                                  placeholder="Écrivez votre question ici")
        bouton.form_submit_button("Demander", on_click=envoyer)
    if etat.llm == "extractif":
        comparer = False
        html('<p class="mode">Mode sans LLM : les réponses sont des phrases recopiées des documents.</p>')
    else:
        comparer = st.checkbox("Comparer avec le LLM seul")

question = etat.pop("a_traiter", None)
if question:
    etat.pop("resultat", None)
    try:
        with st.spinner("Recherche dans les documents"):
            assistant = charger(etat.llm, etat.embeddings)
            reponse = assistant.repondre(question)
            etat.resultat = (reponse, assistant.llm_seul(question) if comparer else None)
    except Exception as e:
        with st.container(key="erreur"):
            st.error(f"Le modèle ne répond pas. Vérifiez qu'Ollama est ouvert et que les modèles sont téléchargés.\n\n{e}")
            st.button("Continuer sans LLM", on_click=lambda: (mode_sans_llm(), poser(question)))

if "resultat" in etat:
    with st.container(key="reponse"):
        afficher(*etat.resultat)

porte = etat.get("porte")
if porte:
    with st.container(key="idees"):
        st.header(f"{porte} : questions fréquentes")
        for i, q in enumerate(PORTES[porte][1]):
            st.button(q, key=f"idee_{i}", on_click=poser, args=(q,), width="stretch")
