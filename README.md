# Mini-RAG local — assistant documentaire agroalimentaire & pharma

[![CI](https://github.com/Ivan-loup/mini_rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ivan-loup/mini_rag/actions/workflows/ci.yml)

Assistant de questions-réponses sur de la documentation technique et réglementaire
(notices de machines, Codex, BPF/GMP), **100 % local** : aucune donnée ne quitte la machine.
Chaque réponse cite le document et la page d'où elle vient, et l'assistant dit
« je ne trouve pas » plutôt que d'inventer.

![Démo](assets/demo_chat.png)

## Pourquoi ce projet

Opérateurs, techniciens de maintenance et responsables qualité perdent du temps à chercher
une valeur (température, capacité, durée de conservation, limite) dans des PDF longs,
parfois multilingues, et dans des référentiels de plusieurs centaines de pages. Ce projet
montre comment construire un assistant fiable et **mesurable** sur ce type de corpus,
sans envoyer de documents à un service externe (confidentialité, nLPD).

## Architecture

```
docs/*.pdf ──► SimpleDirectoryReader (1 document / page)
           ──► métadonnées : fichier, page + titre, domaine, type, langue (docs/sources.csv)
           ──► SentenceSplitter (512 tokens, chevauchement 64)
           ──► embeddings bge-m3 (Ollama, multilingue) ──► Chroma (persistant)

question ──► 10 candidats vectoriels (Chroma) + 10 candidats BM25 (mots-clés)   [filtre agro / pharma]
         ──► fusion RRF ──► reranker bge-reranker-v2-m3 (cross-encoder) ──► top 3 extraits
         ──► prompt « réponds uniquement d'après les extraits »
         ──► LLM local (qwen2.5:3b via Ollama) ──► réponse + sources (fichier, page, score)
```

| Composant | Choix | Raison |
|---|---|---|
| LLM | `qwen2.5:3b` (Ollama) | tourne sur un portable, bon en français |
| Embeddings | `bge-m3` | multilingue : une question en français retrouve un passage allemand ou anglais |
| Base vectorielle | Chroma | embarquée, persistante, sans serveur |
| Mots-clés | BM25 (`bm25s`, racinisation française) | retrouve les références exactes (« EHA 18 », « N°7 ») que les vecteurs confondent |
| Fusion | Reciprocal Rank Fusion | combine deux classements sans calibrer leurs scores |
| Reranker | `BAAI/bge-reranker-v2-m3` (cross-encoder, multilingue) | relit chaque couple question/extrait : +20 points de hit@1 |
| Orchestration | LlamaIndex | chargement PDF, découpage, recherche |
| Interfaces | Streamlit (UI) · interface web TypeScript · FastAPI (API REST) · serveur MCP | même cœur `mini_rag/` pour toutes |

```
mini_rag/          cœur partagé : config, prompts, indexation + requêtes, métriques d'évaluation
app.py             interface Streamlit
api.py             API REST FastAPI (/health, /ask)
mcp_server.py      serveur MCP : la documentation comme outil pour un assistant IA
web/               interface web en TypeScript (Vite, vitest), branchée sur l'API
eval/              jeu de questions de référence + banc d'évaluation + résultats
tests/             tests unitaires et de cohérence du corpus (sans LLM)
docs/sources.csv   liste du corpus : URL, domaine, type, langue, licence
scripts/           téléchargement du corpus
```

## Corpus

12 PDF, environ 1 000 pages ([docs/sources.csv](docs/sources.csv)) :

| Domaine | Documents |
|---|---|
| Agro : notices | pasteurisateurs Milky FJ 15 (DE/EN/FR), EHA 18/27, 50 L ; yaourtière ; pompes GEA Hygia K et Hygia Adapta |
| Agro : référentiels | Codex : principes généraux d'hygiène (HACCP), code d'hygiène pour la viande |
| Pharma | Guide BPF ANSM 2024 (FR, 473 p.), EU GMP Annexe 1 (EN), FDA Process Validation (EN), ICH Q7 (EN) |

Les PDF ne sont pas versionnés : `scripts/download_docs.py` télécharge ceux qui ont une URL
publique. Les notices FJ 15 et EHA n'en ont pas et sont à placer à la main dans `docs/` ;
sans elles, les questions correspondantes échouent. Chaque document garde sa propre licence
(voir `sources.csv`), et les notices de fabricants restent la propriété de leurs auteurs.

Le corpus est volontairement **difficile** : deux notices GEA quasi identiques, des valeurs
proches entre machines voisines, l'Annexe 1 présente en anglais *et* dans le guide français,
et des questions en français sur des textes anglais.

## Installation

Prérequis : Python 3.11, [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:3b && ollama pull bge-m3
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
python scripts/download_docs.py
```

### Sous Windows (PowerShell)

Installer [Python 3.11](https://www.python.org/downloads/) (cocher « Add to PATH »),
[Git](https://git-scm.com/download/win) et [Ollama pour Windows](https://ollama.com/download/windows), puis :

```powershell
ollama pull qwen2.5:3b; ollama pull bge-m3
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt -r requirements-dev.txt
python scripts\download_docs.py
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
`MINI_RAG_RETRIEVAL` (`hybrid` ou `vector`), `MINI_RAG_RERANKER` (vide pour désactiver),
`MINI_RAG_CONTEXT_WINDOW` (contexte du LLM, 8192 par défaut), `MINI_RAG_OLLAMA_URL`…
Au premier lancement, le reranker (environ 2 Go) est téléchargé depuis Hugging Face. (voir [mini_rag/config.py](mini_rag/config.py)).

### Serveur MCP

[mcp_server.py](mcp_server.py) expose la documentation à un assistant IA compatible
[MCP](https://modelcontextprotocol.io) (Claude Code, Claude Desktop…). Tout reste local :
l'assistant lance le serveur sur la machine et lui parle par stdin/stdout.

| Outil | Rôle |
|---|---|
| `search_docs` | extraits les plus pertinents (hybride + reranker) avec document et page, sans LLM |
| `ask` | réponse rédigée par le LLM local, avec ses sources et un indicateur de refus |
| `list_documents` | liste des documents indexés (titre, domaine, type, langue) |

Les trois outils sont en lecture seule et leurs entrées sont validées (longueur, `top_k` de 1 à 10,
domaine `agro` ou `pharma`). Pour l'ajouter à Claude Code :

```bash
claude mcp add mini-rag -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"
```

Sous Windows : `claude mcp add mini-rag -- "$PWD\.venv\Scripts\python.exe" "$PWD\mcp_server.py"`.
Les variables `MINI_RAG_*` s'appliquent aussi, par exemple `-e MINI_RAG_RERANKER=` pour
désactiver le reranker sur une machine avec peu de mémoire.

### Interface web (TypeScript)

[web/](web/) est une interface web en TypeScript strict, sans framework, qui consomme l'API REST :
question, filtre agro / pharma, nombre d'extraits, réponse avec ses sources dépliables (document,
page, extrait), refus signalé, temps de réponse et historique de la session.

- [src/api.ts](web/src/api.ts) : client typé de l'API (mêmes types et mêmes règles de validation que les schémas Pydantic), messages d'erreur clairs (API injoignable, index vide, requête refusée).
- [src/render.ts](web/src/render.ts) : construction de l'affichage ; tout le texte passe par `textContent`, un extrait de PDF ne peut donc pas injecter de HTML.
- 14 tests vitest (client et affichage), typage strict (`strict`, `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`).

```bash
cd web
npm install
npm run build              # puis : uvicorn api:app  ->  http://127.0.0.1:8000/ui
npm run dev                # ou en développement : http://localhost:5173/ui/ (relaie l'API sur :8000)
npm test && npm run typecheck
```

FastAPI sert le build sous `/ui` (et `/` y redirige) : interface et API ont la même origine,
sans configuration CORS.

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

Machine : MacBook Air M2, 8 Go de RAM. LLM `qwen2.5:3b`, embeddings `bge-m3`, chunks 512, top-k 3.
Historique complet : [history.csv](eval/results/history.csv) (runs complets) et
[retrieval_history.csv](eval/results/retrieval_history.csv) (recherche seule).

**Étape 3 : recherche hybride et reranker** (12 PDF, 44 questions, mêmes étiquettes)

| Recherche | hit@1 | hit@3 | MRR | Faits clés | Refus à tort | Non sourcées ⚠️ | **Global** | Latence médiane |
|---|---|---|---|---|---|---|---|---|
| [Vecteurs seuls](eval/results/20261217-1845_v3-vector.md) | 72 % | 92 % | 0,82 | 91 % | 5 % | 5 % | **89 %** | 5,9 s |
| [Hybride + reranker, 20 candidats](eval/results/20261217-1907_v3-hybrid-rerank.md) | 92 % | 97 % | 0,96 | 92 % | 0 % | 3 % | **93 %** | 15,0 s |
| [**Hybride + reranker, 10 candidats** (défaut)](eval/results/20261217-1927_v3-hybrid-rerank-10cand.md) | **95 %** | **97 %** | **0,97** | 92 % | **0 %** | 3 % | **93 %** | 12,6 s |

Comparaison des variantes en mode recherche seule (`--retrieval-only`, sans LLM, 39 questions) :

| Variante | hit@1 | hit@3 | MRR | Temps de recherche |
|---|---|---|---|---|
| Vecteurs | 72 % | 92 % | 0,82 | 0,04 s |
| Hybride (vecteurs + BM25, RRF) | 72 % | 90 % | 0,82 | 0,04 s |
| Vecteurs + reranker | 90 % | 95 % | 0,93 | 2,9 s |
| Hybride + reranker (20 candidats) | 92 % | 97 % | 0,95 | 3,3 s |
| **Hybride + reranker (10 candidats)** | **95 %** | **97 %** | **0,97** | **1,5 s** |

**Ce que l'étape 3 a montré :**

- **Le reranker est le levier principal** : la bonne page arrive en tête dans 95 % des cas,
  contre 72 % avec les seuls vecteurs. Le cross-encoder relit question et extrait ensemble,
  au lieu de comparer deux vecteurs calculés séparément.
- **BM25 seul n'apporte rien en moyenne, mais corrige les références exactes.** « Pompe N°7 »
  de l'EHA (noyée par 200 pages de pompes GEA) revient en 1re position. En revanche, BM25 gêne
  sur les questions françaises posées à des textes anglais (FDA, ICH). Le reranker arbitre
  entre les deux, d'où la combinaison.
- **Plus de candidats ne veut pas dire mieux :** 10 candidats font aussi bien que 20, en deux
  fois moins de temps.
- **Le prix, c'est la latence.** Sur un Mac de 8 Go, le reranker, l'embedding et le LLM se
  partagent la mémoire, et la réponse passe de 6 à 13 s. Sur un PC avec une carte graphique
  dédiée, l'écart devrait se réduire. À mesurer.
- **Le goulot d'étranglement est maintenant le LLM.** Sur les 3 échecs restants, la bonne
  page est trouvée 2 fois sur 3, mais le modèle 3B paraphrase « de mémoire » (définitions
  HACCP). Prochain levier : un LLM plus gros sur le PC Windows (`qwen2.5:14b`).
- **Correction du jeu de questions :** l'analyse des échecs a montré que 3 questions
  (définitions de limite critique, nettoyage et désinfection, inspection ante-mortem) avaient
  aussi leur réponse sur d'autres pages que le glossaire. Ces pages ont été ajoutées aux pages
  acceptées, et toutes les variantes ont été remesurées avec les mêmes étiquettes.

**Historique des étapes précédentes** (anciennes étiquettes, non comparables directement) :

| Run | Corpus | Questions | hit@3 | Non sourcées | Global |
|---|---|---|---|---|---|
| [v1](eval/results/20261217-1735_baseline.md) | 3 PDF (~120 p.) | 25 | 77 % | 25 % | 76 % |
| [v2](eval/results/20261217-1815_baseline-v2-corpus12.md) | 12 PDF (~1 000 p.) | 44 | 85 % | 14 % | 89 % |

Le passage de 3 à 12 PDF a fait apparaître la régression « pompe N°7 » (le mot « pompe »
ramenait les notices GEA) et 14 % de réponses « de mémoire », ce qui a motivé l'étape 3.

**Limites de la mesure :**

- **Bruit du LLM :** avec 44 questions, un écart de ±5 points sur le score global n'est pas
  significatif. Des questions changent de résultat d'un run à l'autre sans changement de
  recherche. Les métriques de recherche, elles, sont déterministes.
- **Juge LLM :** un juge `qwen2.5:3b` s'est montré peu fiable, et `mistral` 7B ne tient pas en
  8 Go à côté du RAG. Le juge est en option (`--judge`, `--judge-url`), à calibrer sur
  quelques jugements humains.

Pour ajouter une métrique sans relancer le LLM : `python eval/run_eval.py --rescore`.

## Tests et intégration continue

```bash
pip install -r requirements-dev.txt
pytest                 # métriques, recherche BM25/RRF, serveur MCP, cohérence corpus <-> questions
ruff check . && ruff format --check .
```

À chaque push, [GitHub Actions](.github/workflows/ci.yml) lance le lint, les tests Python et ceux
de l'interface TypeScript (typage, vitest, build) sur **Ubuntu et Windows** (Python 3.11, Node 22). La CI n'a besoin ni d'Ollama, ni des PDF, ni du reranker
(PyTorch) : les tests ne touchent pas aux modèles, et l'installation prend environ une minute.
Les dépendances sont figées dans `requirements.txt` pour que la CI et les machines locales
utilisent les mêmes versions.

## Pistes suivantes

Déjà fait : recherche hybride (BM25 + vecteurs, fusion RRF) et reranker multilingue, validés
avec le banc d'évaluation, et serveur MCP (voir [eval/results/retrieval_history.csv](eval/results/retrieval_history.csv)).

- LLM plus gros (`qwen2.5:14b`) sur machine avec GPU : le goulot est désormais la génération.
- Docker Compose (app + Ollama).
- Anonymisation des données personnelles et gestion des droits d'accès par document.

## Licence

Code sous licence [MIT](LICENSE). Les documents du corpus ne sont pas couverts par cette licence.
