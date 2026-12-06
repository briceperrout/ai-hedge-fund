# AI Hedge Fund : des agents LLM qui peuvent bloquer un modèle de trading

Un modèle statistique propose des trades, un comité de LLM peut les bloquer, et seul du code Python
déterministe touche à l'argent. Reste à savoir si ce comité sert à quelque chose.

C'est un projet de recherche et d'apprentissage. Il ne passe aucun ordre réel et ne promet aucune
performance. D'ailleurs, sur huit ans de tests, le signal ne choisit pas mieux que le hasard. Ce qui
m'intéressait, c'est la méthode : construire un tel système sans qu'il triche, puis mesurer ce que les
LLM apportent vraiment.

## Architecture

```mermaid
flowchart LR
    subgraph G["Statistique"]
        P[(Prix, VIX, taux<br/>SQLite)] --> X[XGBoost<br/>probabilité que l'objectif<br/>soit atteint avant le stop]
        O[Optuna<br/>walk-forward] -.hyperparamètres.-> X
    end
    subgraph M["Mémoire — Qdrant"]
        N[Dépêches RSS<br/>dépôts SEC]
        J[Journal d'expérience<br/>leçons des pertes]
    end
    subgraph D["Comité — LangGraph"]
        B1[Bull<br/>Llama 3.1 8B] --> C[CRO<br/>Qwen 2.5 32B]
        B2[Bear<br/>Llama 3.1 8B] --> C
    end
    X -- "p ≥ 70 %" --> DOS[Dossier<br/>d'investissement]
    N --> DOS
    J --> DOS
    DOS --> B1
    DOS --> B2
    C -- "JSON validé par Pydantic<br/>autoriser ou bloquer" --> K[Python<br/>Kelly fractionné<br/>stop-loss, objectif]
    K --> E[Exécution<br/>simulateur]
    E -- "trade perdant" --> A[Autopsie]
    A --> J
```

L'ensemble repose sur trois règles.

1. Le LLM ne peut que bloquer. Sa sortie est un objet `VetoDecision` strict (`extra="forbid"`, avec
   des validateurs de cohérence) : il ne choisit ni la valeur, ni la taille, ni le stop, et il ne peut
   pas créer un ordre que XGBoost n'a pas émis.
2. Dans le doute, on ne trade pas. Modèle éteint, JSON invalide après trois relances, délai dépassé :
   le verdict devient un veto de sécurité.
3. Rien ne regarde le futur. Variables, cibles, dépêches et leçons sont filtrées par date, et le modèle
   ne s'entraîne que sur des trades dont on connaissait déjà l'issue.

Tout tourne en local : Ollama et LM Studio pour les modèles, Qdrant pour les vecteurs, SQLite pour les prix.

## Résultats

### Le signal ne choisit pas mieux que le hasard

Sur 2023 (hors échantillon), le moteur seul fait +1,73 % (Sharpe de 1,29 sur 24 trades), quand le
S&P 500 prend +26,7 %. Ce Sharpe flatteur repose sur trop peu de trades. Rejoué de 2019 à novembre
2026, il ne tient plus.

| De 2019 à nov. 2026 | Univers d'origine (10) | Valeurs jamais vues (40) | S&P 500 |
|---|---|---|---|
| Rendement | +2,4 % | +15,5 % | +236 % |
| Ratio de Sharpe | 0,08 | 0,27 | — |
| Perte maximale | −21,1 % | −20,2 % | — |
| Écart entre la valeur désignée et la moyenne du jour | +0,06 % (t = 0,19) | −0,17 % (t = −0,67) | — |

Un taux de réussite élevé ne prouve rien ici. Avec un objectif à 1,5 ATR et un stop à 3 ATR, une
entrée au hasard gagne déjà une fois sur deux. Or, les jours de signal, la valeur désignée ne fait pas
mieux que la moyenne de l'univers. Le gain apparent sur les 40 valeurs vient en fait du calendrier :
les signaux se concentrent sur 2020 et 2022, deux années où acheter après une chute rapportait. (Les t
de Student sont calculés par blocs de dix séances, parce que les trades se chevauchent.)

### Le veto sert-il à quelque chose ?

`run_experiment.py` rejoue la même période avec les mêmes signaux, dans trois configurations :

| Bras | Politique |
|---|---|
| A | tout signal est exécuté |
| B | débat Bull/Bear puis veto du CRO |
| C | veto tiré au hasard, au même taux que le CRO, répété N fois (témoin) |

Sur 2023, un veto aléatoire à 30 % fait déjà baisser le Sharpe : médiane de 0,74 sur 30 tirages
(entre 0,17 et 1,34 dans 90 % des tirages), contre 1,29 sans veto. Filtrer n'est donc pas gratuit, et le
CRO n'a de valeur que s'il sort du haut de cette distribution.

Pourtant, le bras B n'a pas encore tourné avec les modèles prévus : Llama 3.1 8B et Qwen 2.5 32B
demandent plus de mémoire que ma machine n'en a. Un essai de dix jours avec un petit modèle a validé la
chaîne (5 signaux, 0 JSON rejeté, 1 autopsie), sans rien dire de la qualité des verdicts.

Il reste aussi un biais qu'aucun backtest ne corrige. Un LLM entraîné après 2023 « connaît » 2023. La
seule mesure propre, c'est le paper-trading en temps réel, avec deux portefeuilles côte à côte, l'un
soumis au veto et l'autre non (`run_live.py`).

### Les LLM comme lecteurs des dépôts SEC

Deuxième piste : faire lire aux LLM les 8-K, 10-Q et 10-K, et en tirer onze variables chiffrées pour
XGBoost (`FilingSignals`, validé par Pydantic et contrôlé contre les données XBRL de la SEC). L'essai
porte sur six dépôts d'Apple, avec un modèle de 3 milliards de paramètres. Résultat : chiffre
d'affaires exact 3 fois sur 4, BPA 2 fois sur 4, 75 % des citations retrouvées, 3 minutes par
document. Impossible en revanche de juger l'utilité prédictive sous 100 dépôts lus, donc ces variables
restent désactivées (`ENABLE_FILING_FEATURES=false`).

## Ce que les tests ont attrapé

En faisant réellement tourner le système, quatre défauts sont apparus.

- Un P/E faux d'un facteur dix sur NVDA : les prix étaient ajustés des divisions d'actions, pas les BPA.
- Un plantage silencieux quand XGBoost s'entraînait après le chargement de PyTorch sur macOS (deux runtimes OpenMP).
- Une erreur « Event loop is closed » au deuxième signal : `asyncio.run` fermait la boucle dont dépendaient les clients HTTP des modèles.
- Des relances qui n'avaient jamais lieu, parce que le SDK levait l'erreur de validation avant le code de relance.

La suite de 138 tests tourne sans réseau ni LLM. Elle couvre le verrou Pydantic, Kelly, l'absence de
fuite temporelle, le moteur d'exécution et la chaîne de décision. J'ai vérifié les tests anti-fuite par
mutation : une moyenne mobile centrée ou une purge retirée les font bien échouer.

## Installation et utilisation

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
python -m pytest                          # tests
python -m data_pipeline.fetch_history     # prix et indicateurs macro
python run_backtest.py --no-llm           # moteur quantitatif seul, 2023
python run_experiment.py                  # les trois bras (modèles requis pour le bras B)
python run_robustness.py                  # 2019 à aujourd'hui, deux univers, référence aléatoire
```

Pour le comité, il faut [Ollama](https://ollama.com) avec `llama3.1:8b` et [LM Studio](https://lmstudio.ai)
avec un Qwen 2.5 32B en mode serveur. Qdrant est optionnel (une base embarquée prend le relais). Les
autres scripts (`run_live.py`, `run_filings_study.py`, `dashboard.py`) affichent leur aide avec `--help`.

## Et sur Azure ?

Rien n'est déployé sur Azure pour l'instant. Le CRO passe déjà par un client OpenAI, donc changer
d'endpoint suffirait pour lui. Voici la correspondance envisagée :

| Brique locale | Équivalent Azure |
|---|---|
| Bull/Bear (Ollama), CRO (LM Studio) | Déploiements Azure OpenAI dans Azure AI Foundry |
| Graphe LangGraph | Conservé, ou Agent Service de Foundry |
| Qdrant | Azure AI Search (index vectoriel) |
| SQLite | Azure Database for PostgreSQL |
| Boucle quotidienne `run_live.py` | Container Apps Job planifié |
| `.env` | Key Vault + identité managée |
| Infrastructure | Bicep |

## Limites

- Aucun avantage de sélection, sur huit ans et cinquante valeurs.
- Kelly suppose des probabilités fiables, or celles de XGBoost ne sont pas calibrées.
- Biais du survivant : l'univers est choisi aujourd'hui, avec des valeurs qui ont bien tourné.
- Exécution idéalisée : achat à l'ouverture, coûts forfaitaires de 5 points de base.
- Contamination des LLM en backtest, et dépêches historiques incomplètes.
- Le connecteur Alpaca (paper) existe mais n'a jamais été testé.

## La suite

1. Faire tourner le bras B avec les modèles cibles.
2. Laisser le paper-trading tourner plusieurs mois et publier la courbe, quelle qu'elle soit.
3. Lire tous les dépôts de l'univers et relancer `run_filings_study.py` à cette échelle.

---

*Projet personnel à but éducatif. Rien ici ne constitue un conseil en investissement.*
