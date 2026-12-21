"""Étape 4 : indexation des passages dans la base vectorielle Chroma."""
import hashlib
import json

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma

from .corpus import charger_passages
from .embeddings import creer_embeddings


def texte_a_vectoriser(p) -> str:
    """Le titre du document est ajouté au passage pour lui donner son contexte."""
    return f"{p.metadata['titre']}\n{p.page_content}"


class Index:
    def __init__(self, cfg):
        self.passages = charger_passages(cfg.corpus, cfg.decoupage, cfg.taille_min, cfg.taille_max)
        textes = [texte_a_vectoriser(p) for p in self.passages]
        self.embeddings, modele = creer_embeddings(cfg, textes)
        # Le nom de la collection dépend du contenu et du modèle : si le corpus change,
        # une nouvelle collection est créée et l'ancienne n'est jamais utilisée par erreur.
        contenu = json.dumps([[t, p.metadata] for t, p in zip(textes, self.passages)],
                             ensure_ascii=False, sort_keys=True)
        empreinte = hashlib.sha256(f"{cfg.embeddings}|{modele}|{contenu}".encode()).hexdigest()[:16]
        client = chromadb.PersistentClient(cfg.index, settings=Settings(anonymized_telemetry=False))
        self.base = Chroma(client=client, collection_name=f"corpus-{empreinte}",
                           embedding_function=self.embeddings,
                           collection_metadata={"hnsw:space": "cosine"})
        self._par_id = {p.metadata["passage_id"]: p for p in self.passages}
        if len(self.base.get(include=[])["ids"]) != len(self.passages):
            self.base.add_texts(textes, metadatas=[p.metadata for p in self.passages],
                                ids=list(self._par_id))

    def chercher(self, question: str, k: int) -> list[tuple]:
        """Retourne les k passages les plus proches avec leur similarité cosinus."""
        trouves = self.base.similarity_search_with_score(question, k=min(k, len(self.passages)))
        return [(self._par_id[d.metadata["passage_id"]], 1 - distance) for d, distance in trouves]
