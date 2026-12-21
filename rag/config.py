"""Configuration : valeurs par défaut, modifiables par le fichier .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

REFUS = "Information non disponible dans les documents fournis."

# Similarité cosinus minimale du meilleur passage. Sous ce seuil, l'assistant refuse
# sans appeler le LLM. L'échelle des scores dépend du modèle d'embeddings.
# "lexical" est calibré (voir le rapport). Les autres valeurs sont volontairement basses :
# à ajuster avec les scores affichés par `python cli.py eval`.
SEUILS = {"lexical": 0.15, "ollama": 0.40, "huggingface": 0.40, "openai": 0.25}


def _env(nom, defaut):
    return field(default_factory=lambda: os.getenv(nom) or defaut)


@dataclass
class Config:
    corpus: str = _env("RAG_CORPUS", str(RACINE / "corpus_X"))
    index: str = _env("RAG_INDEX", str(RACINE / ".index"))
    embeddings: str = _env("RAG_EMBEDDINGS", "ollama")  # ollama | huggingface | openai | lexical
    llm: str = _env("RAG_LLM", "ollama")                # ollama | openai | extractif
    ollama_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_llm: str = _env("OLLAMA_LLM", "qwen2.5:3b")
    ollama_embeddings: str = _env("OLLAMA_EMBEDDINGS", "bge-m3")
    hf_embeddings: str = _env("HF_EMBEDDINGS", "BAAI/bge-m3")
    openai_llm: str = _env("OPENAI_LLM", "gpt-4o-mini")
    openai_embeddings: str = _env("OPENAI_EMBEDDINGS", "text-embedding-3-small")
    decoupage: str = _env("RAG_DECOUPAGE", "groupe")    # groupe (300-800 car.) | section
    taille_min: int = 300
    taille_max: int = 800
    k: int = field(default_factory=lambda: int(os.getenv("RAG_K") or 4))
    seuil: float | None = field(
        default_factory=lambda: float(os.environ["RAG_SEUIL"]) if os.getenv("RAG_SEUIL") else None)

    @property
    def seuil_effectif(self) -> float:
        return self.seuil if self.seuil is not None else SEUILS[self.embeddings]
