# Mini-RAG local — assistant technique pour l'agroalimentaire

Assistant de questions-réponses sur de la documentation technique (manuels de pasteurisateurs,
guide d'hygiène HACCP du Codex), **100 % local** : aucune donnée ne quitte la machine.
Chaque réponse cite le document et la page d'où elle vient, et l'assistant dit
« je ne trouve pas » plutôt que d'inventer.

![Démo](assets/demo_chat.png)

## Pourquoi ce projet

Les opérateurs et techniciens de maintenance perdent du temps à chercher une valeur
(température, capacité, procédure) dans des PDF longs, parfois multilingues. Ce projet
montre comment construire un assistant fiable et **mesurable** sur ce type de corpus,
sans envoyer de documents à un service externe (confidentialité, nLPD).

## Architecture

```
docs/*.pdf ──► SimpleDirectoryReader (1 document / page, métadonnées fichier + page)
           ──► SentenceSplitter (512 tokens, chevauchement 64)
           ──► embeddings bge-m3 (Ollama, multilingue) ──► Chroma (persistant)

question ──► recherche top-k dans Chroma ──► prompt « réponds uniquement d'après les extraits »
         ──► LLM local (qwen2.5:3b via Ollama) ──► réponse + sources (fichier, page, score)
```

| Composant | Choix | Raison |
|---|---|---|
| LLM | `qwen2.5:3b` (Ollama) | tourne sur un portable, bon en français |
| Embeddings | `bge-m3` | multilingue : une question en français retrouve un passage allemand ou anglais |
| Base vectorielle | Chroma | embarquée, persistante, sans serveur |
| Orchestration | LlamaIndex | chargement PDF, découpage, recherche |
| Interfaces | Streamlit (UI) · FastAPI (API REST) | même cœur `mini_rag/` pour les deux |

```
mini_rag/          cœur partagé : config, prompts, indexation + requêtes, métriques d'évaluation
app.py             interface Streamlit
api.py             API REST FastAPI (/health, /ask)
eval/              jeu de questions de référence + banc d'évaluation + résultats
tests/             tests unitaires (sans LLM)
docs/              corpus PDF
```

## Installation

Prérequis : Python 3.11, [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:3b && ollama pull bge-m3
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### Sous Windows (PowerShell)

Installer [Python 3.11](https://www.python.org/downloads/) (cocher « Add to PATH »),
[Git](https://git-scm.com/download/win) et [Ollama pour Windows](https://ollama.com/download/windows), puis :

```powershell
ollama pull qwen2.5:3b; ollama pull bge-m3
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
pytest
python eval\run_eval.py --label baseline-windows
```

Les variables d'environnement s'écrivent différemment :

```powershell
$env:MINI_RAG_LLM_MODEL = "qwen2.5:14b"
python eval\run_eval.py --label rag-14b --judge --judge-model qwen2.5:14b
Remove-Item Env:MINI_RAG_LLM_MODEL
```

L'index Chroma n'est pas versionné : il est reconstruit automatiquement au premier lancement.

## Utilisation

```bash
streamlit run app.py          # interface web (indexe les PDF au premier lancement)
uvicorn api:app --reload      # API REST, doc interactive sur http://127.0.0.1:8000/docs
```

Toute la configuration se change par variables d'environnement, sans toucher au code :
`MINI_RAG_LLM_MODEL`, `MINI_RAG_EMBED_MODEL`, `MINI_RAG_TOP_K`, `MINI_RAG_CHUNK_SIZE`,
`MINI_RAG_OLLAMA_URL`… (voir [mini_rag/config.py](mini_rag/config.py)).

## Évaluation de la qualité

Un assistant qui « a l'air de marcher » ne suffit pas : on mesure sa qualité sur un
**jeu de 25 questions de référence** ([eval/questions.jsonl](eval/questions.jsonl)),
écrites à la main à partir des PDF, avec pour chacune la page attendue et les faits clés.

Catégories : faits chiffrés, procédures, définitions, listes, pièges entre modèles voisins
(EHA 18 / EHA 27), questions **multilingues** (le manuel FJ 15 est en allemand, anglais et
français), et questions **hors corpus** où la bonne réponse est de refuser.

| Niveau | Métrique | Méthode |
|---|---|---|
| Recherche | hit@1, hit@3, hit@5, MRR@10 | la bonne page est-elle dans les k premiers extraits ? |
| Réponse | faits clés présents | les valeurs attendues figurent dans la réponse (déterministe) |
| Réponse | refus corrects / refus à tort | l'assistant dit « je ne trouve pas » quand il faut, et seulement là |
| Juge LLM | correct, fidèle | un second modèle local compare la réponse à la référence et aux extraits |

```bash
python eval/run_eval.py --label baseline                       # ~quelques minutes
python eval/run_eval.py --label baseline --judge --judge-model mistral
MINI_RAG_TOP_K=5 python eval/run_eval.py --label top5          # comparer une variante
```

Le juge peut tourner sur une machine plus puissante que le RAG (Ollama lancé là-bas avec
`OLLAMA_HOST=0.0.0.0`, accessible sur le réseau local uniquement) :

```bash
python eval/run_eval.py --label juge-14b --judge --judge-model qwen2.5:14b --judge-url http://<ip-machine>:11434
```

Chaque run produit un rapport Markdown dans [eval/results/](eval/results/) et ajoute une
ligne à `history.csv`, pour comparer les configurations entre elles.

### Résultats

Baseline (`qwen2.5:3b`, `bge-m3`, chunks 512, top-k 3), sur un MacBook Air M2 avec 8 Go de RAM.
Rapport complet : [eval/results/20261217-1735_baseline.md](eval/results/20261217-1735_baseline.md).

| hit@1 | hit@3 | hit@5 | MRR@10 | Faits clés | Refus corrects | Refus à tort | **Global** | Latence médiane |
|---|---|---|---|---|---|---|---|---|
| 64 % | 77 % | 86 % | 0,73 | 75 % | 100 % | 9 % | **76 %** | 5,4 s |

**Ce que l'évaluation a révélé :**

- **Le multilingue fonctionne** (100 %) : grâce à `bge-m3`, une question en français retrouve
  la fiche technique du FJ 15, et le LLM répond en français.
- **Pas d'invention hors corpus** (100 % de refus corrects). Par exemple, au « débit de la
  pompe du FJ 15 » (le FJ 15 n'a pas de pompe), l'assistant répond qu'il ne trouve pas.
- **Les définitions sont le point faible** (33 %). La page des définitions du Codex n'arrive
  pas dans le top 3 : le LLM répond alors *de mémoire* (« limite critique ») au lieu de
  refuser. C'est une hallucination plausible que seule la mesure par page révèle.
  → Prochaine étape : recherche hybride BM25 et reranker, puis on mesure le gain.
- **Des refus à tort quand l'information est bien là** (contenance de 35 L, mise en chauffe
  de 15 min) : la bonne page est récupérée, mais le petit modèle 3B ne la repère pas.
- **Limite des métriques automatiques :** le contrôle par faits clés a validé à tort une
  réponse vague sur nettoyage et désinfection, d'où l'intérêt d'un juge LLM. Mais un juge
  `qwen2.5:3b` s'est montré peu fiable (il a rejeté une réponse correcte), et `mistral` 7B
  ne tient pas en 8 Go à côté du RAG. Le juge est donc en option : à utiliser avec un modèle
  plus gros, et à calibrer sur quelques jugements humains.

## Tests

```bash
pytest
```

## Pistes suivantes

- Recherche hybride (BM25 + vecteurs) et reranker multilingue, à valider avec le banc d'évaluation.
- Serveur MCP pour interroger la documentation depuis un agent (Claude Desktop, etc.).
- Docker Compose (app + Ollama), intégration continue GitHub Actions.
- Anonymisation des données personnelles et gestion des droits d'accès par document.
