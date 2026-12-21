"""Étape 3 : embeddings. Trois fournisseurs neuronaux et un repli local sans téléchargement."""
import hashlib
import math
import re
import unicodedata

from langchain_core.embeddings import Embeddings

TRONCATURE = 5  # « absent » et « absence » donnent la même racine « absen »
VIDES = set("""a ai ait as au aucun aucune aux avec avoir c ce cela ces cet cette ceux chaque combien comment d dans de des
dois doit doivent donc dont du elle elles en entre es est et etaient etait etant ete etre eu faire fait faut font il ils
j je l la le les leur leurs lors lui m ma mais me mes moi mon n ne ni nos notre nous on ont ou par pas peut peuvent peux
plus pour pouvez pourquoi puis qu quand que quel quelle quelles quels qui quoi s sa sans se sera ses si son sont sous sur
t ta te tes toi ton tous tout toute toutes tu un une vos votre vous y universite""".split())


def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte.lower().replace("œ", "oe"))
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return re.sub(r"(?<=\d)[ \u202f](?=\d{3}\b)", "", texte)  # 15 000 -> 15000


def jetons(texte: str) -> list[str]:
    mots = re.findall(r"[a-z]+|\d+", normaliser(texte))
    return [m if m.isdigit() else m[:TRONCATURE].rstrip("sx") or m for m in mots if m not in VIDES and (len(m) > 1 or m.isdigit())]


class EmbeddingsLexicaux(Embeddings):
    """TF-IDF haché dans un espace de dimension fixe.

    Rapproche les textes qui partagent des mots (tronqués à 5 lettres), sans comprendre les synonymes.
    Un mot absent du corpus garde un IDF maximal : une question hors sujet obtient donc un score faible.
    """

    def __init__(self, corpus: list[str], dimension: int = 4096):
        self.dimension = dimension
        self.n = len(corpus)
        self.df: dict[str, int] = {}
        for texte in corpus:
            for j in set(jetons(texte)):
                self.df[j] = self.df.get(j, 0) + 1

    def _vecteur(self, texte: str) -> list[float]:
        v = [0.0] * self.dimension
        comptes: dict[str, int] = {}
        for j in jetons(texte):
            comptes[j] = comptes.get(j, 0) + 1
        for j, tf in comptes.items():
            idf = math.log((1 + self.n) / (1 + self.df.get(j, 0))) + 1
            case = int(hashlib.md5(j.encode()).hexdigest(), 16) % self.dimension
            v[case] += (1 + math.log(tf)) * idf
        norme = math.sqrt(sum(x * x for x in v))
        if norme == 0:  # Chroma n'accepte pas un vecteur nul en distance cosinus
            v[0] = norme = 1.0
        return [x / norme for x in v]

    def embed_documents(self, texts):
        return [self._vecteur(t) for t in texts]

    def embed_query(self, text):
        return self._vecteur(text)


def creer_embeddings(cfg, textes: list[str]) -> tuple[Embeddings, str]:
    """Retourne le modèle et son nom (utilisé pour identifier l'index)."""
    if cfg.embeddings == "lexical":
        return EmbeddingsLexicaux(textes), f"tfidf-tronc{TRONCATURE}-dim4096"
    if cfg.embeddings == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=cfg.ollama_embeddings, base_url=cfg.ollama_url), cfg.ollama_embeddings
    if cfg.embeddings == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=cfg.openai_embeddings), cfg.openai_embeddings
    if cfg.embeddings == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=cfg.hf_embeddings,
                                     encode_kwargs={"normalize_embeddings": True}), cfg.hf_embeddings
    raise ValueError(f"Fournisseur d'embeddings inconnu : {cfg.embeddings}")
