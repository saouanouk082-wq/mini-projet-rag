"""Étapes 5 à 8 : pipeline RAG complet, sources et refus."""
import re
from dataclasses import dataclass, field

from .config import REFUS, Config
from .embeddings import EmbeddingsLexicaux
from .generation import (SYSTEME_RAG, SYSTEME_SEUL, appeler, citations, controler, creer_llm, est_refus,
                         prompt_rag)
from .index import Index


@dataclass
class Source:
    numero: int
    document_id: str
    fichier: str
    titre: str
    version: str
    date: str
    url: str
    sections: list[str]
    extraits: list[str]
    score: float


@dataclass
class Reponse:
    question: str
    texte: str
    disponible: bool
    sources: list[Source] = field(default_factory=list)
    recuperes: list[tuple] = field(default_factory=list)  # tous les passages, avec leur score
    motif_refus: str = ""

    def afficher(self) -> str:
        lignes = [self.texte]
        for s in self.sources:
            lignes.append(f"\n[{s.numero}] {s.fichier}, section(s) : " +
                          " et ".join(f"« {x} »" for x in s.sections) +
                          f" (version {s.version}, {s.date}, similarité {s.score:.2f})")
            lignes += [f"    « {e} »" for e in s.extraits]
        return "\n".join(lignes)


class Assistant:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.index = Index(self.cfg)
        self.llm = creer_llm(self.cfg)
        blocs = [f"{s} {t}" for p in self.index.passages for s, t in self._sections(p)]
        self._lexical = EmbeddingsLexicaux(blocs)

    @staticmethod
    def _sections(p) -> list[tuple[str, str]]:
        return re.findall(r"^## (.+)\n(.+)$", p.page_content, flags=re.M)

    def _proximite(self, a: str, b: str) -> float:
        va, vb = self._lexical.embed_documents([a, b])
        return sum(x * y for x, y in zip(va, vb))

    def _source(self, numero, p, score, reference: str) -> Source:
        """Ne garde, dans un passage cité, que les sections proches de la question et de la réponse."""
        notes = [(self._proximite(reference, f"{s} {t}"), s, t) for s, t in self._sections(p)]
        maxi = max(n for n, _, _ in notes)
        garde = [(s, t) for n, s, t in notes if n >= 0.5 * maxi]
        m = p.metadata
        return Source(numero, m["document_id"], m["fichier"], m["titre"], m["version"], m["date_publication"],
                      m["source_url"], [s for s, _ in garde], [t for _, t in garde], score)

    def _refus(self, question, recuperes, motif) -> Reponse:
        return Reponse(question, REFUS, False, [], recuperes, motif)

    def repondre(self, question: str) -> Reponse:
        question = question.strip()
        if not question:
            return self._refus(question, [], "question vide")
        recuperes = self.index.chercher(question, self.cfg.k)

        # Barrière 1 : aucun passage assez proche, le LLM n'est pas appelé.
        if recuperes[0][1] < self.cfg.seuil_effectif:
            return self._refus(question, recuperes, f"meilleure similarité {recuperes[0][1]:.2f} "
                                                    f"inférieure au seuil {self.cfg.seuil_effectif:.2f}")
        if self.llm is None:
            return self._extractif(question, recuperes)

        passages = [p for p, _ in recuperes]
        message = prompt_rag(question, passages)
        problemes = []
        for _ in range(2):
            suite = f"\n\nTa réponse précédente a été rejetée ({problemes[0]}). Corrige-la." if problemes else ""
            texte = appeler(self.llm, SYSTEME_RAG, message + suite)
            # Barrière 2 : le LLM juge que les passages ne répondent pas.
            if est_refus(texte):
                return self._refus(question, recuperes, "le LLM n'a pas trouvé la réponse dans les passages")
            # Barrière 3 : citations et nombres vérifiés par le code.
            problemes = controler(texte, question, passages)
            if not problemes:
                sources = [self._source(n, *recuperes[n - 1], f"{question} {texte}") for n in citations(texte)]
                return Reponse(question, texte, True, sources, recuperes)
        return self._refus(question, recuperes, f"réponse rejetée par les contrôles : {problemes[0]}")

    def _extractif(self, question, recuperes) -> Reponse:
        """Sans LLM : recopie la section la plus proche, et une seconde si elle est presque aussi proche."""
        notes = sorted(((self._proximite(question, f"{p.metadata['titre']} {s} {t}"), i, s, t)
                        for i, (p, _) in enumerate(recuperes, 1) for s, t in self._sections(p)), reverse=True)
        if notes[0][0] < self.cfg.seuil_effectif:
            return self._refus(question, recuperes, "aucune section assez proche de la question")
        garde = [n for n in notes[:2] if n[0] >= 0.75 * notes[0][0]]
        par_passage: dict[int, list] = {}
        for _, i, s, t in garde:
            par_passage.setdefault(i, []).append((s, t))
        sources = []
        for i, contenu in par_passage.items():
            p, score = recuperes[i - 1]
            source = self._source(i, p, score, question)
            source.sections, source.extraits = [s for s, _ in contenu], [t for _, t in contenu]
            sources.append(source)
        return Reponse(question, " ".join(f"{t} [{i}]" for _, i, _, t in garde), True, sources, recuperes)

    def llm_seul(self, question: str) -> str:
        """Référence de comparaison : même LLM, même question, sans aucun document."""
        if self.llm is None:
            raise RuntimeError("Le mode extractif n'a pas de LLM à comparer.")
        return appeler(self.llm, SYSTEME_SEUL, question)
