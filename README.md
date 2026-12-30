# Assistant documentaire de l'université X (mini-projet RAG)

L'assistant répond aux questions des étudiants à partir des 10 documents du dossier `corpus_X`. Il cite les passages utilisés et refuse de répondre quand l'information n'est pas dans les documents.

## Installation

Il faut Python 3.10 ou plus récent.

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux / Mac
pip install -r requirements.txt
```

Pour utiliser le LLM, il faut installer Ollama (https://ollama.com/download) et télécharger les deux modèles :

```bash
ollama pull qwen2.5:3b
ollama pull bge-m3
```

## Lancer le projet

```bash
streamlit run app.py                                   # application
jupyter notebook notebook_rag.ipynb                    # notebook
python cli.py ask "Puis-je m'inscrire en début octobre ?"
python cli.py eval --llm-seul                          # comparaison LLM seul / RAG
python -m pytest                                       # tests
```

On peut aussi lancer le projet sans LLM, en ajoutant `--llm extractif --embeddings lexical` aux commandes `cli.py` (ou en choisissant ces options dans l'application). Dans ce cas, l'assistant recopie les passages les plus proches.

Les résultats de l'évaluation sont enregistrés dans le dossier `resultats`.

## Organisation du code

- `rag/corpus.py` : lecture des documents et découpage en passages
- `rag/embeddings.py` : embeddings
- `rag/index.py` : base vectorielle Chroma
- `rag/generation.py` : prompts et vérification des réponses
- `rag/pipeline.py` : pipeline RAG complet
- `rag/evaluation.py` : évaluation
- `app.py` et `interface/` : application Streamlit, style et dessin du campus
- `comparaison_colab.ipynb` : comparaison LLM seul / RAG sur Google Colab
- `rapport.pdf` : rapport du projet
- `evaluation/` : 11 questions ajoutées et éléments clés utilisés pour le score

Le seuil de similarité se règle avec `RAG_SEUIL` dans un fichier `.env` (voir `.env.example`). Le seuil de `bge-m3` (0,40) est une valeur de départ, à ajuster avec les scores affichés par `eval`.
