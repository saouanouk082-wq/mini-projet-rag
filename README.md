# Assistant documentaire de l'université X

Mini-projet RAG : l'assistant répond aux questions des étudiants à partir des 10 documents de `corpus_X/`,
cite ses sources et refuse de répondre quand l'information n'y est pas.

## Installation

Il faut Python 3.10 ou plus récent.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### Avec un LLM local (recommandé)

Installez [Ollama](https://ollama.com/download), puis téléchargez les deux modèles (environ 3 Go au total) :

```bash
ollama pull qwen2.5:3b
ollama pull bge-m3
```

### Avec OpenAI

Copiez `.env.example` vers `.env`, mettez `RAG_LLM=openai` et `RAG_EMBEDDINGS=openai`, puis ajoutez votre clé.

### Sans LLM ni téléchargement de modèle

Ajoutez `--llm extractif --embeddings lexical` aux commandes, ou choisissez ces options dans l'application.
L'assistant recopie alors les passages les plus proches sans reformuler.

## Utilisation

```bash
streamlit run app.py                                   # application web
jupyter notebook notebook_rag.ipynb                    # notebook pas à pas
python cli.py ask "Puis-je m'inscrire en début octobre ?"
python cli.py passages                                 # affiche le découpage
python cli.py eval --llm-seul                          # RAG contre LLM seul
python -m pytest                                       # tests, sans réseau ni LLM
```

`eval` écrit un CSV par jeu de questions dans `resultats/`. Trois colonnes y sont vides : la note humaine du RAG,
celle du LLM seul et un commentaire. Remplissez-les, car le score automatique ne vérifie que la présence de mots clés.

## Fonctionnement

1. `rag/corpus.py` lit les documents (UTF-16 ou UTF-8), répare le CSV des questions et découpe en passages de 300 à 800 caractères.
2. `rag/embeddings.py` calcule les embeddings.
3. `rag/index.py` indexe les passages et leurs métadonnées dans Chroma.
4. `rag/generation.py` contient les prompts et les contrôles de la réponse.
5. `rag/pipeline.py` enchaîne recherche, génération, sources et refus.
6. `rag/evaluation.py` calcule les scores.

L'assistant refuse dans trois cas :

- aucun passage ne dépasse le seuil de similarité ;
- le LLM juge que les passages ne contiennent pas la réponse ;
- la réponse n'a pas de citation valide, ou contient un nombre absent des passages cités, même après un second essai.

## Réglage du seuil

Le seuil `lexical` (0,15) a été choisi à partir des scores mesurés. Les seuils des autres modèles sont des valeurs de départ
prudentes, qui n'ont pas été calibrées. Lancez `python cli.py eval`, comparez les valeurs `sim=` des questions hors sujet
et des autres, puis fixez `RAG_SEUIL` dans `.env`.

## Données

`corpus_X/` contient les fichiers fournis, sans modification. `evaluation/` contient les ajouts du projet :
11 questions supplémentaires et les éléments clés servant au score automatique.

## Démonstration

`demo_video.mp4` (1 min 23, sous-titrée, sans son) montre l'application en mode sans LLM.
