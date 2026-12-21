"""Tests sans réseau : le LLM est remplacé par un faux modèle aux réponses programmées."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from rag.config import RACINE, REFUS, Config
from rag.corpus import charger_passages, charger_questions
from rag.embeddings import EmbeddingsLexicaux
from rag.evaluation import score_elements
from rag.generation import citations, controler
from rag.pipeline import Assistant

CORPUS = RACINE / "corpus_X"


class FauxLLM:
    def __init__(self, *reponses):
        self.reponses, self.messages = list(reponses), []

    def invoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(text=self.reponses.pop(0))


@pytest.fixture
def assistant(tmp_path):
    return Assistant(Config(index=str(tmp_path), embeddings="lexical", llm="extractif", decoupage="groupe",
                            seuil=None, k=4))


def test_questions_mal_formees_reparees():
    q = charger_questions(CORPUS / "questions_test.csv")
    assert len(q) == 15
    assert q[0]["question_id"] == "Q01" and q[0]["source_attendue"] == "DOC-002"
    assert "force majeure, maladie" in q[0]["reponse_attendue"]
    assert q[13]["type"] == "hors_sujet" and q[13]["source_attendue"] == ""


def test_passages_taille_et_metadonnees():
    passages = charger_passages(CORPUS)
    assert len({p.metadata["document_id"] for p in passages}) == 10
    assert all(300 <= len(p.page_content) <= 800 for p in passages)
    for cle in ("titre", "type", "date_publication", "version", "source_url", "fichier", "sections"):
        assert all(p.metadata[cle] for p in passages)


def test_aucune_section_perdue():
    par_groupe = " ".join(p.metadata["sections"] for p in charger_passages(CORPUS))
    for p in charger_passages(CORPUS, "section"):
        assert p.metadata["sections"] in par_groupe


def test_hors_sujet_refuse_sans_appeler_le_llm(assistant):
    assistant.llm = FauxLLM()
    r = assistant.repondre("Quelle est la capitale de l'Australie ?")
    assert r.texte == REFUS and not r.sources and not assistant.llm.messages


def test_reponse_avec_source(assistant):
    r = assistant.repondre("Puis-je m'inscrire après le 15 septembre ?")
    assert r.disponible and r.sources[0].fichier == "02_inscriptions.md"
    assert r.sources[0].extraits


def test_exemple_de_l_enonce(assistant):
    """Les deux sections attendues par l'énoncé sont citées quand le LLM les utilise."""
    question = "Est-ce que je peux m'inscrire à l'université X en début octobre ?"
    rang = [p.metadata["document_id"] for p, _ in assistant.index.chercher(question, 4)].index("DOC-002") + 1
    assistant.llm = FauxLLM("Non, l'inscription administrative se fait avant le 15 septembre. Une demande de dérogation "
                            f"peut être déposée jusqu'au 30 septembre en cas de force majeure ou de maladie [{rang}].")
    r = assistant.repondre(question)
    assert r.sources[0].fichier == "02_inscriptions.md"
    assert r.sources[0].sections == ["Inscription administrative", "Dérogation"]


def test_reponse_llm_acceptee(assistant):
    assistant.llm = FauxLLM("Non, la limite est de 3 documents pour 21 jours [1].")
    r = assistant.repondre("Puis-je emprunter 12 livres à la bibliothèque ?")
    assert r.disponible and [s.document_id for s in r.sources] == ["DOC-007"]
    assert r.sources[0].sections == ["Emprunt"]


def test_refus_du_llm(assistant):
    assistant.llm = FauxLLM(REFUS)
    assert not assistant.repondre("Quel est le montant mensuel de la bourse sociale ?").disponible


def test_nombre_invente_corrige_puis_refuse(assistant):
    question = "Quelle est la durée minimale d'un stage de licence ?"
    assistant.llm = FauxLLM("Il dure 18 semaines [1].", "Il dure 12 semaines minimum [1].")
    assert assistant.repondre(question).disponible
    assert "18" in assistant.llm.messages[1][1][1]
    assistant.llm = FauxLLM("Il dure 18 semaines [1].", "Il dure 18 semaines [1].")
    r = assistant.repondre(question)
    assert r.texte == REFUS and "18" in r.motif_refus


def test_citations_et_controles(assistant):
    passages = [p for p, _ in assistant.index.chercher("Wi-Fi appareils", 2)]
    assert citations("a [1][2], b [1, 3]") == [1, 2, 3]
    assert controler("Oui.", "", passages) and controler("Oui [9].", "", passages)
    assert controler("La limite est de 3 appareils [1].", "", passages) == []  # « trois » dans le texte


def test_score_elements():
    assert score_elements("La session a lieu en Fevrier.", "février") == 1
    assert score_elements("Il faut 112 points", "12") == 0


def test_vecteurs_normalises():
    e = EmbeddingsLexicaux(["stage de licence"])
    assert abs(sum(x * x for x in e.embed_query("stage")) - 1) < 1e-9 and any(e.embed_query("???"))


def test_integration_ollama(tmp_path):
    """Vérifie les vrais clients LangChain contre un serveur qui imite l'API d'Ollama."""
    lex = EmbeddingsLexicaux([p.page_content for p in charger_passages(CORPUS)])

    class Serveur(BaseHTTPRequestHandler):
        def do_POST(self):
            corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/embed":
                textes = corps["input"] if isinstance(corps["input"], list) else [corps["input"]]
                rep = {"model": corps["model"], "embeddings": lex.embed_documents(textes)}
            else:
                rep = {"model": corps["model"], "created_at": "2026-01-01T00:00:00Z", "done": True,
                       "done_reason": "stop",
                       "message": {"role": "assistant", "content": "La durée est de 12 semaines minimum [1]."}}
            donnees = json.dumps(rep).encode() + b"\n"
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(donnees)))
            self.end_headers()
            self.wfile.write(donnees)

        def log_message(self, *a):
            pass

    serveur = HTTPServer(("127.0.0.1", 0), Serveur)
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    a = Assistant(Config(index=str(tmp_path), embeddings="ollama", llm="ollama", seuil=0.1,
                         ollama_url=f"http://127.0.0.1:{serveur.server_port}"))
    r = a.repondre("Quelle est la durée minimale d'un stage de licence ?")
    assert r.disponible and r.sources[0].document_id == "DOC-006"
    assert "12 semaines" in a.llm_seul("Durée du stage ?")
    serveur.shutdown()
