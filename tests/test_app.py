"""Test de l'interface, sans LLM."""
from streamlit.testing.v1 import AppTest

from rag.config import RACINE, REFUS


def lancer(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_LLM", "extractif")
    monkeypatch.setenv("RAG_EMBEDDINGS", "lexical")
    monkeypatch.setenv("RAG_INDEX", str(tmp_path))
    return AppTest.from_file(str(RACINE / "app.py"), default_timeout=30).run()


def test_porte_puis_question(monkeypatch, tmp_path):
    app = lancer(monkeypatch, tmp_path)
    app.button(key="porte_5").click().run()
    app.button(key="idee_0").click().run()
    assert not app.exception
    reponse, _ = app.session_state["resultat"]
    assert reponse.sources[0].document_id == "DOC-010"


def test_question_hors_sujet(monkeypatch, tmp_path):
    app = lancer(monkeypatch, tmp_path)
    app.text_input(key="saisie").set_value("Quelle est la capitale de l'Australie ?")
    next(b for b in app.button if b.label == "Demander").click().run()
    assert not app.exception and app.session_state["resultat"][0].texte == REFUS
