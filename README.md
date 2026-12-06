# AI Hedge Fund — des agents LLM qui peuvent bloquer un modèle de trading, et la mesure de ce qu'ils apportent

Un modèle statistique propose des trades, un comité de LLM a le droit de les bloquer, et du code
Python déterministe garde seul la main sur l'argent.

Projet de recherche et d'apprentissage : aucun ordre réel, aucune promesse de performance. Conclusion
provisoire : testé sur huit ans, le signal ne choisit pas mieux que le hasard. L'intérêt est dans la
méthode : construire un tel système sans qu'il triche, et mesurer ce que les LLM y apportent vraiment.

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

Trois règles :

1. **Le LLM ne peut que bloquer.** Sa sortie est un `VetoDecision` strict (`extra="forbid"`,
   validateurs de cohérence). Il ne choisit ni la valeur, ni la taille, ni le stop, et ne peut pas
   créer un ordre que XGBoost n'a pas émis.
2. **En cas de doute, on ne trade pas.** Modèle éteint, JSON invalide après trois relances, délai
   dépassé : veto de sécurité.
3. **Rien ne regarde le futur.** Variables, cibles, dépêches et leçons sont filtrées par date ; le
   modèle ne s'entraîne que sur des trades dont l'issue était déjà connue.

Tout tourne en local : Ollama et LM Studio pour les modèles, Qdrant pour les vecteurs, SQLite pour les prix.

## Résultats

### Le signal ne choisit pas mieux que le hasard

Sur 2023 (hors échantillon), le moteur seul fait +1,73 % (Sharpe 1,29, 24 trades) contre +26,7 % pour
le S&P 500. Ce Sharpe repose sur trop peu de trades : rejoué de 2019 à novembre 2026, le résultat ne tient pas.

| 2019 – nov. 2026 | Univers d'origine (10) | Valeurs jamais vues (40) | S&P 500 |
|---|---|---|---|
| Rendement | +2,4 % | +15,5 % | +236 % |
| Ratio de Sharpe | 0,08 | 0,27 | — |
| Perte maximale | −21,1 % | −20,2 % | — |
| Écart entre la valeur désignée et la moyenne du jour | +0,06 % (t = 0,19) | −0,17 % (t = −0,67) | — |

Un taux de réussite élevé ne prouve rien : avec un objectif à 1,5 ATR et un stop à 3 ATR, une entrée au
hasard gagne une fois sur deux. Les jours de signal, la valeur désignée ne bat pas la moyenne de
l'univers. Le gain apparent sur les 40 valeurs vient du calendrier : les signaux se concentrent sur
2020 et 2022, où acheter après une chute rapportait. Les t de Student sont calculés par blocs de dix
séances, parce que les trades se chevauchent.

### Valeur du veto : une expérience contrôlée

`run_experiment.py` rejoue la même période avec les mêmes signaux, dans trois bras :

| Bras | Politique |
|---|---|
| A | tout signal est exécuté |
| B | débat Bull/Bear puis veto du CRO |
| C | veto tiré au hasard, au même taux que le CRO, répété N fois (témoin) |

Sur 2023, un veto aléatoire à 30 % fait déjà baisser le Sharpe (médiane 0,74 sur 30 tirages,
intervalle 5 %–95 % de 0,17 à 1,34, contre 1,29 sans veto). Le CRO n'a de valeur que s'il sort du
haut de cette distribution.

**Le bras B n'a pas encore été exécuté avec les modèles prévus** : Llama 3.1 8B et Qwen 2.5 32B
demandent plus de mémoire que la machine de développement. Un essai de dix jours avec un petit modèle a
validé la chaîne (5 signaux, 0 JSON rejeté, 1 autopsie), sans rien dire de la qualité des verdicts.

Réserve de fond : un LLM entraîné après 2023 « connaît » 2023. La seule mesure sans ce biais est le
paper-trading en temps réel, avec deux portefeuilles côte à côte, l'un soumis au veto et l'autre non
(`run_live.py`).

### Le LLM comme lecteur des dépôts SEC

Seconde piste : faire lire aux LLM les 8-K, 10-Q et 10-K, et en tirer onze variables chiffrées pour
XGBoost (`FilingSignals`, validé par Pydantic, contrôlé contre les données XBRL de la SEC).
Essai sur six dépôts d'Apple avec un modèle de 3 milliards de paramètres : chiffre d'affaires exact
3 fois sur 4, BPA 2 sur 4, citations retrouvées à 75 %, 3 minutes par document. L'utilité prédictive
n'est pas mesurable sous 100 dépôts lus ; ces variables restent désactivées (`ENABLE_FILING_FEATURES=false`).

## Ce que les tests ont attrapé

- **Un P/E faux d'un facteur dix** sur NVDA : prix ajustés des divisions d'actions, BPA non ajustés.
- **Un plantage silencieux** quand XGBoost s'entraîne après le chargement de PyTorch sur macOS (deux runtimes OpenMP).
- **« Event loop is closed » au deuxième signal** : `asyncio.run` fermait la boucle des clients HTTP des modèles.
- **Des relances qui n'avaient jamais lieu** : le SDK levait l'erreur de validation avant le code de relance.

La suite (138 tests, sans réseau ni LLM) couvre le verrou Pydantic, Kelly, l'absence de fuite
temporelle, le moteur d'exécution et la chaîne de décision. Les tests anti-fuite ont été vérifiés par
mutation : une moyenne mobile centrée ou une purge retirée les font échouer.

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

Comité IA : [Ollama](https://ollama.com) avec `llama3.1:8b`, et [LM Studio](https://lmstudio.ai) avec
un Qwen 2.5 32B en mode serveur. Qdrant est optionnel (base embarquée sinon). Les autres scripts
(`run_live.py`, `run_filings_study.py`, `dashboard.py`) affichent leur aide avec `--help`.

## Passage au cloud : correspondance avec Azure

Rien n'est déployé sur Azure. Le CRO utilise déjà un client OpenAI : changer d'endpoint suffit pour lui.

| Brique locale | Équivalent Azure |
|---|---|
| Bull/Bear (Ollama), CRO (LM Studio) | Déploiements Azure OpenAI dans Azure AI Foundry |
| Graphe LangGraph | Conservé, ou Agent Service de Foundry |
| Qdrant | Azure AI Search (index vectoriel) |
| SQLite | Azure Database for PostgreSQL |
| Boucle quotidienne `run_live.py` | Container Apps Job planifié |
| `.env` | Key Vault + identité managée |
| Infrastructure | Bicep |

## Limites connues

- **Pas d'avantage de sélection**, sur huit ans et cinquante valeurs.
- **Probabilités non calibrées** : Kelly suppose des probabilités fiables, celles de XGBoost ne le sont pas.
- **Biais du survivant** : univers choisi aujourd'hui.
- **Exécution idéalisée** : ouverture, coûts forfaitaires de 5 points de base.
- **Contamination des LLM en backtest**, et dépêches historiques incomplètes.
- Connecteur Alpaca (paper) présent mais **non testé**.

## Suite prévue

1. Exécuter le bras B avec les modèles cibles.
2. Faire tourner le paper-trading plusieurs mois et publier la courbe, quelle qu'elle soit.
3. Lire tous les dépôts de l'univers et relancer `run_filings_study.py` à cette échelle.

---

*Projet personnel à but éducatif. Rien ici ne constitue un conseil en investissement.*
