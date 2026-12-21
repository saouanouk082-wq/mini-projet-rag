"""Étape 9 : évaluation du RAG et comparaison avec le LLM seul."""
import csv
import re
from pathlib import Path

from .config import RACINE
from .corpus import charger_questions, lire_csv
from .embeddings import normaliser
from .generation import est_refus


def score_elements(texte: str, attendus: str) -> float | None:
    """Part des éléments clés présents. « | » sépare les éléments, « / » les variantes acceptées."""
    if not attendus:
        return None
    t = normaliser(texte)
    groupes = [[normaliser(v) for v in g.split("/")] for g in attendus.split("|")]

    def present(v):
        fin = r"(?!\w)" if v[-1].isdigit() else ""
        return re.search(r"(?<!\w)" + re.escape(v) + fin, t)
    return sum(any(present(v) for v in g) for g in groupes) / len(groupes)


def evaluer(assistant, chemin_questions, avec_llm_seul=False) -> list[dict]:
    cles = {l["question_id"]: l["elements_cles"] for l in lire_csv(RACINE / "evaluation/elements_cles.csv")}
    lignes = []
    for q in charger_questions(chemin_questions):
        r = assistant.repondre(q["question"])
        docs = [p.metadata["document_id"] for p, _ in r.recuperes]
        attendus = [d for d in q["source_attendue"].split("|") if d]
        cites = {s.document_id for s in r.sources}
        texte = re.sub(r"\[[\d\s,;]+\]", "", r.texte)
        ligne = {
            "question_id": q["question_id"], "type": q["type"], "question": q["question"],
            "reponse_attendue": q["reponse_attendue"], "sources_attendues": "|".join(attendus),
            "reponse_rag": r.texte, "sources_citees": "|".join(sorted(cites)),
            "sections_citees": " | ".join(x for s in r.sources for x in s.sections),
            "documents_recuperes": "|".join(dict.fromkeys(docs)),
            "similarite_max": round(r.recuperes[0][1], 3), "motif_refus": r.motif_refus,
            "rappel_documents": sum(d in docs for d in attendus) / len(attendus) if attendus else "",
            "rang_premier_bon": next((i for i, d in enumerate(docs, 1) if d in attendus), "") if attendus else "",
            "decision_correcte": int(r.disponible == bool(attendus)),
            "source_correcte": int(bool(cites & set(attendus))) if attendus else "",
            "elements_rag": score_elements(texte, cles.get(q["question_id"], "")) if attendus else "",
        }
        if avec_llm_seul:
            seul = assistant.llm_seul(q["question"])
            ligne |= {"reponse_llm_seul": seul,
                      "decision_correcte_llm_seul": int(est_refus(seul) != bool(attendus)),
                      "elements_llm_seul": score_elements(seul, cles.get(q["question_id"], "")) if attendus else ""}
        # Colonnes à remplir à la main : un contrôle par mots-clés ne détecte pas tout.
        ligne |= {"note_humaine_rag_0_1_2": "", "note_humaine_llm_seul_0_1_2": "", "commentaire": ""}
        lignes.append(ligne)
    return lignes


def moyenne(lignes, champ):
    valeurs = [l[champ] for l in lignes if l.get(champ) not in ("", None)]
    return sum(valeurs) / len(valeurs) if valeurs else None


def resumer(lignes) -> dict:
    dans = [l for l in lignes if l["sources_attendues"]]
    hors = [l for l in lignes if not l["sources_attendues"]]
    resume = {
        "Questions": len(lignes),
        "Rappel des documents attendus": moyenne(dans, "rappel_documents"),
        "Bon document au premier rang": sum(l["rang_premier_bon"] == 1 for l in dans) / len(dans) if dans else None,
        "Questions du corpus : réponse donnée": moyenne(dans, "decision_correcte"),
        "Questions du corpus : bonne source citée": moyenne(dans, "source_correcte"),
        "Questions du corpus : éléments clés présents": moyenne(dans, "elements_rag"),
        "Questions hors sujet : refus": moyenne(hors, "decision_correcte"),
    }
    if lignes and "reponse_llm_seul" in lignes[0]:
        resume["LLM seul : éléments clés présents"] = moyenne(dans, "elements_llm_seul")
        resume["LLM seul : refus hors sujet"] = moyenne(hors, "decision_correcte_llm_seul")
    return resume


def enregistrer(lignes, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=lignes[0].keys(), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
