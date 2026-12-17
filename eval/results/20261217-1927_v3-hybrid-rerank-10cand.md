# Évaluation mini-RAG — v3-hybrid-rerank-10cand

*2026-12-17 19:27* · 44 questions · recherche `hybrid` + reranker `BAAI/bge-reranker-v2-m3` · LLM `qwen2.5:3b` · embeddings `bge-m3` · chunks 512/64 · top-k 3

## Synthèse

| Métrique | Valeur | Ce que ça mesure |
|---|---|---|
| hit@1 / hit@3 / hit@5 | 95 % / 97 % / 100 % | la bonne page est dans les k premiers extraits |
| MRR@10 | 0.97 | rang moyen de la bonne page (1 = toujours en tête) |
| Faits clés présents | 92 % | la réponse contient les valeurs attendues |
| Refus à tort | 0 % | « je ne trouve pas » alors que l'info existe |
| Refus corrects | 100 % | « je ne trouve pas » quand l'info n'existe pas |
| Réponses non sourcées ⚠️ | 3 % | réponse donnée sans la bonne page dans les extraits (« de mémoire ») |
| **Score global** | **93 %** | question traitée correctement |
| Latence médiane | 12.6 s | temps de réponse (CPU/GPU local) |

## Par catégorie

| Catégorie | Score |
|---|---|
| definition | 67 % |
| fait | 92 % |
| hors-corpus | 100 % |
| liste | 100 % |
| multilingue | 100 % |
| piege-modele | 100 % |
| procedure | 100 % |

## Détail

✅ correct · ❌ incorrect · ⚠️ répondu sans source pertinente

| | id | Rang bonne page | Réponse |
|---|---|---|---|
| ✅ | eha-01 | 1 | La température maximale de pasteurisation de l'EHA 18 est de 92°C. |
| ✅ | eha-02 | 1 | La puissance électrique de l'EHA 27 est de 27KW. |
| ✅ | eha-03 | 1 | Le rendement horaire de l'EHA 18 est de 200 litres à l'heure à 80°C. |
| ✅ | eha-04 | 1 | Remplissage du réservoir d'eau : environ 35 litres, jusqu’à 5 cm au-dessus du flotteur. |
| ✅ | eha-05 | 1 | Pour pasteuriser à 78°C avec un EHA, il faut régler la température de l'eau à 82°C. |
| ✅ | eha-06 | 1 | 15 minutes de mise en chauffe sont nécessaires avant de commencer la pasteurisation. |
| ✅ | eha-07 | 1 | Après utilisation, le serpentin doit être nettoyé avec de l'eau et une balle spongieuse 4 à 5 fois par l'entrée jus N°1. En fin de saison, il est recommandé d'a |
| ✅ | eha-08 | 1 | Il faut vérifier le sens de rotation de la pompe N°7 et inverser les pôles si nécessaire. |
| ✅ | fj-01 | 1 | La capacité maximale du pasteurisateur FJ 15 est de 14 litres. |
| ✅ | fj-02 | 1 | La puissance de chauffage du FJ 15 en version 230V est de 2,8 kW. |
| ✅ | fj-03 | 1 | Le FJ 15 pèse 6 kg. |
| ✅ | fj-04 | 1 | La température de l'eau peut être réglée entre 20°C et 99°C. |
| ✅ | fj-05 | 1 | Pour obtenir un lait à 76 °C avec le FJ 15, il faut régler la température à 82 °C et la durée à 10 minutes. |
| ✅ | fj-06 | 1 | Si l'écran du FJ 15 affiche ER2 ou ER3 et que le FJ15 ne fonctionne pas, il faut débranchez et appeler un service autorisé - ne pas réparer vous-même. |
| ✅ | fj-07 | 1 | Pour réactiver le FJ 15 après un déclenchement de la protection contre la surchauffe, vous devrez suivre ces étapes :  1. Attendre que le pasteurisateur soit re |
| ✅ | fj-08 | 1 | La durée de garantie du FJ 15 est de 12 mois. |
| ✅ | haccp-01 | 1 | Les sept principes du système HACCP sont les suivants :  1. Procéder à une analyse des dangers et identifier des mesures de maîtrise. 2. Déterminer les points c |
| ✅ | haccp-02 | 1 | Un point critique pour la maîtrise (CCP) est une étape où une ou plusieurs mesures de maîtrise, essentielles pour maîtriser un danger significatif, sont appliqu |
| ✅ | haccp-03 | 1 | Selon le Codex, la désinfection est une étape supplémentaire après le nettoyage. Le nettoyage enlève les résidus alimentaires et la saleté, tandis que la désinf |
| ✅ | haccp-04 | 1 | Le personnel doit se laver les mains selon le Codex dans les cas suivants :  - Avant de manipuler les aliments ; - En revenant de pause ; - Immédiatement après  |
| ❌ ⚠️ | haccp-05 | 4 | La première étape de l'application du système HACCP est décrite en tant que "Point critique pour la maîtrise" (Point critique pour la maîtrise ou CCP). |
| ❌ | haccp-06 | 1 | Une limite critique est un seuil ou un niveau de paramètre (comme la température, la durée, le pH, la viscosité, etc.) qui, lorsqu'il est dépassé ou dépassé, in |
| ✅ | refus-01 | n/a | Je ne trouve pas cette information dans la documentation. |
| ✅ | refus-02 | n/a | Je ne trouve pas cette information dans la documentation. |
| ✅ | refus-03 | n/a | Je ne trouve pas cette information dans la documentation. |
| ✅ | yaourt-01 | 1 | La yaourtière 140 pots est préréglée à 45°C. |
| ✅ | yaourt-02 | 1 | Une fois la maturation finie, il faut contrôler l’acidité Dornic. Pour le yaourt étuvé, le taux d’acidité doit être de 70 à 80°D. |
| ✅ | yaourt-03 | 1 | Après 2H30 à 3H00 d'étuvage, vérifier que les yaourts sont bien pris (pour la 1ère fabrication). |
| ✅ | past50-01 | 1 | La puissance de la résistance du pasteurisateur 50 litres est de 6 KWatts. |
| ✅ | past50-02 | 1 | Le volume d'eau du bain-marie du pasteurisateur 50 litres est de 20 litres. |
| ✅ | past50-03 | 1 | Avant toute mise en chauffe du pasteurisateur 50 litres, il faut lancer un refroidissement afin que le bain-marie soit plein d'eau et que les résistances ne cha |
| ✅ | gea-01 | 1 | La fréquence de mise en marche autorisée pour une pompe GEA Hygia ne doit pas dépasser 15 mises en marche par heure. |
| ✅ | gea-02 | 1 | La température maximale du fluide pour une pompe GEA Hygia K en version stérilisation (SIP) est de 140 °C. |
| ✅ | gea-03 | 1 | L'intérêt du support de palier ADAPTA sur les pompes GEA Hygia est qu'il permet le remplacement simple et rapide du moteur tout en laissant la pompe dans la con |
| ❌ | viande-01 | 1 | L'inspection ante-mortem, selon le Codex, devrait faire partie intégrante d'un système global de production de la viande basé sur l'analyse des risques. Elle de |
| ✅ | viande-02 | 2 | Le Codex définit la viande fraîche comme étant toute partie d'un animal qui est destinée à la consommation humaine et qui conserve ses caractéristiques naturell |
| ✅ | pharma-01 | 1 | Les dossiers de lot doivent être conservés un an après la date de péremption du lot correspondant, ou au moins cinq ans après la certification du lot par la per |
| ✅ | pharma-02 | 1 | Selon la FDA, les trois étapes de la validation des procédés sont :  1. **Stage 1 – Process Design**: La commercialisation du processus est définie lors de cett |
| ✅ | pharma-03 | 1 | Selon l'ICH Q7, les échantillons de réserve doivent être conservés pendant un an après la date de péremption du lot fixée par le fabricant, ou pendant trois ans |
| ✅ | pharma-04 | 1 | La limite de particules de 0,5 µm par m³ en zone de grade A est de 3 520. |
| ✅ | pharma-05 | 1 | Une boîte de sédimentation peut être exposée pendant un maximum de 4 heures, sauf si spécifié contrairement dans le tableau. Si les boîtes de sédimentation sont |
| ✅ | pharma-06 | 1 | La stratégie de contrôle de la contamination (CCS) dans l'Annexe 1 EU GMP sert à définir tous les points c ritiques de contrôle et à évaluer l'efficacité des mo |
| ✅ | refus-04 | n/a | Je ne trouve pas cette information dans la documentation. |
| ✅ | refus-05 | n/a | Je ne trouve pas cette information dans la documentation. |
