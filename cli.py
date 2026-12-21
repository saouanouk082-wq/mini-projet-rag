"""Utilisation en ligne de commande.

    python cli.py ask "Puis-je m'inscrire en début octobre ?"
    python cli.py passages
    python cli.py eval --llm-seul
Options communes : --llm ollama|openai|extractif  --embeddings ollama|huggingface|openai|lexical
"""
import argparse
import sys

from rag.config import RACINE, Config


def main():
    p = argparse.ArgumentParser(description="Assistant documentaire de l'université X")
    p.add_argument("commande", choices=["ask", "passages", "eval"])
    p.add_argument("question", nargs="?")
    p.add_argument("--llm")
    p.add_argument("--embeddings")
    p.add_argument("--decoupage", choices=["groupe", "section"])
    p.add_argument("--seuil", type=float)
    p.add_argument("--llm-seul", action="store_true", help="compare aussi avec le LLM sans documents")
    a = p.parse_args()
    if a.commande == "ask" and not a.question:
        p.error("indiquez une question")

    cfg = Config(**{c: getattr(a, c) for c in ("llm", "embeddings", "decoupage", "seuil")
                    if getattr(a, c) is not None})
    if a.llm_seul and cfg.llm == "extractif":
        p.error("--llm-seul demande un vrai LLM (--llm ollama ou openai)")

    from rag.pipeline import Assistant
    assistant = Assistant(cfg)
    if a.commande == "passages":
        for x in assistant.index.passages:
            print(f"--- {x.metadata['passage_id']} | {x.metadata['fichier']} | {len(x.page_content)} caractères")
            print(x.page_content + "\n")
    elif a.commande == "ask":
        print(assistant.repondre(a.question).afficher())
        if a.llm_seul:
            print("\n--- LLM seul, sans documents ---\n" + assistant.llm_seul(a.question))
    else:
        from rag.evaluation import enregistrer, evaluer, resumer
        for nom, chemin in [("questions_test", f"{cfg.corpus}/questions_test.csv"),
                            ("questions_supplementaires", RACINE / "evaluation/questions_supplementaires.csv")]:
            lignes = evaluer(assistant, chemin, a.llm_seul)
            sortie = RACINE / "resultats" / f"{nom}_{cfg.embeddings}_{cfg.llm}_{cfg.decoupage}.csv"
            enregistrer(lignes, sortie)
            print(f"\n== {nom} ({cfg.embeddings} / {cfg.llm} / {cfg.decoupage}, seuil {cfg.seuil_effectif})")
            for l in lignes:
                ok = "ok " if l["decision_correcte"] and l["elements_rag"] in ("", None, 1.0) else "?? "
                print(f"{ok}{l['question_id']} sim={l['similarite_max']:.2f} {l['reponse_rag'][:95]}")
            for k, v in resumer(lignes).items():
                print(f"  {k} : " + ("-" if v is None else str(v) if isinstance(v, int) else f"{v:.0%}"))
            print(f"  Détail : {sortie.relative_to(RACINE)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "connect" in f"{type(e).__name__} {e}".lower():
            sys.exit(f"Service inaccessible : {e}\nLancez Ollama, ou utilisez --embeddings lexical --llm extractif.")
        raise
