# Mini-RAG local — assistant documentaire agroalimentaire & pharma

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

question ──► recherche top-k dans Chroma (filtre optionnel agro / pharma) ──► prompt « réponds uniquement d'après les extraits »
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
pip install -r requirements.txt
python scripts/download_docs.py
```

### Sous Windows (PowerShell)

Installer [Python 3.11](https://www.python.org/downloads/) (cocher « Add to PATH »),
[Git](https://git-scm.com/download/win) et [Ollama pour Windows](https://ollama.com/download/windows), puis :

```powershell
ollama pull qwen2.5:3b; ollama pull bge-m3
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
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

Configuration : `qwen2.5:3b`, `bge-m3`, chunks 512, top-k 3, sur un MacBook Air M2 avec 8 Go de RAM.
Historique complet : [eval/results/history.csv](eval/results/history.csv).

| Run | Corpus | Questions | hit@3 | MRR | Faits clés | Refus corrects | Refus à tort | Non sourcées ⚠️ | **Global** |
|---|---|---|---|---|---|---|---|---|---|
| [v1](eval/results/20261217-1735_baseline.md) | 3 PDF (~120 p.) | 25 | 77 % | 0,73 | 75 % | 100 % | 9 % | 25 % | **76 %** |
| [v2](eval/results/20261217-1815_baseline-v2-corpus12.md) | 12 PDF (~1 000 p.) | 44 | 85 % | 0,76 | 91 % | 100 % | 5 % | 14 % | **89 %** |
| v2, mêmes 25 questions que v1 | 12 PDF | 25 | 77 % | 0,72 | 86 % | 100 % | 9 % | — | **84 %** |

**Ce que l'évaluation a révélé :**

- **La recherche résiste à un corpus 10 fois plus gros.** Sur les 25 questions d'origine, hit@3
  reste à 77 %. `bge-m3` retrouve aussi bien un passage anglais (FDA, ICH, Annexe 1) depuis une
  question en français.
- **Mais une régression apparaît, et c'est un cas réel :** « que vérifier sur la pompe N°7 de l'EHA ? »
  ne trouve plus la bonne page, car le mot « pompe » ramène maintenant les 200 pages de notices
  de pompes GEA. → C'est l'argument pour la recherche hybride, le reranker et le filtre par document.
- **Les réponses « de mémoire » sont le vrai risque.** Dans 14 % des réponses, aucune bonne page
  n'était dans les extraits, et le modèle a quand même répondu (définitions HACCP, inspection
  ante-mortem). Certaines semblent justes et passent le contrôle par faits clés. La métrique
  « non sourcées », qui croise la réponse avec la recherche, les détecte sans juge LLM.
- **Le LLM ajoute du bruit d'un run à l'autre.** Trois questions ont changé de résultat sans
  aucun changement de recherche. Avec 25 à 44 questions, un écart de ±5 points n'est pas
  significatif. Il faut comparer les variantes sur les métriques de recherche (déterministes),
  ou répéter les runs.
- **Pas d'invention hors corpus** (100 % de refus corrects, y compris « Swissmedic » et « prix »).
- **Limite du juge LLM :** un juge `qwen2.5:3b` s'est montré peu fiable (il a rejeté une réponse
  correcte), et `mistral` 7B ne tient pas en 8 Go à côté du RAG. Le juge est donc en option :
  à utiliser sur une machine plus puissante (`--judge-url`), et à calibrer sur quelques jugements humains.

Pour ajouter une métrique sans relancer le LLM : `python eval/run_eval.py --rescore`.

## Tests

```bash
pytest
```

## Pistes suivantes

- Recherche hybride (BM25 + vecteurs) et reranker multilingue, à valider avec le banc d'évaluation.
- Serveur MCP pour interroger la documentation depuis un agent (Claude Desktop, etc.).
- Docker Compose (app + Ollama), intégration continue GitHub Actions.
- Anonymisation des données personnelles et gestion des droits d'accès par document.

## Licence

Code sous licence [MIT](LICENSE). Les documents du corpus ne sont pas couverts par cette licence.
