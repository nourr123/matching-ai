# Explications du projet, en français simple

Ce document explique **tout le projet pas à pas**, pour pouvoir le présenter et le défendre en entretien.
Pas besoin d'être expert : chaque idée est illustrée par un exemple concret.

---

## 1. Présentation générale

### Le problème de Matchy+
Matchy+ met en relation des **clients** et des **prestataires** (plombiers, électriciens, femmes de ménage,
professeurs…). Le client n'écrit pas « je veux la catégorie Plomberie ». Il écrit comme il parle :

* « J'ai une fuite d'eau sous l'évier » (français) ;
* « nheb sabbek fi msaken, 3andi mochkla fil robinet » (darija en lettres latines) ;
* « il y a de l'eau partout dans ma cuisine » (il ne dit même pas « plombier ») ;
* « plombié urjent » (fautes de frappe).

L'application doit quand même trouver **les bons prestataires** : *pertinents* (le bon métier),
*disponibles*, et *proches*.

### Pourquoi un moteur de matching « IA » ?
Une simple recherche par mots-clés échoue : « sabbek » n'apparaît dans aucune fiche de prestataire, et
« eau partout » ne contient pas le mot « plombier ». Il faut **comprendre le sens** de la phrase. C'est ce que
fait très bien un **LLM** (grand modèle de langage, comme ChatGPT).

### Le rôle de notre application
1. Lire la demande et **comprendre le besoin** (avec le LLM).
2. **Choisir** les prestataires du bon métier, disponibles.
3. Les **classer** avec une formule claire (sens + distance + note).
4. **Expliquer** chaque proposition en une phrase en français (avec le LLM, sans rien inventer).
5. Dire honnêtement « **aucun prestataire** » quand le catalogue ne couvre pas la demande (ex. vétérinaire).

---

## 2. Technologies utilisées

| Technologie | À quoi elle sert, simplement |
|---|---|
| **Python** | Le langage du projet : simple à lire, très utilisé en IA. |
| **LLM** (Large Language Model) | Un programme entraîné sur énormément de textes, capable de comprendre une phrase et d'y répondre. Ici : comprendre la demande, puis rédiger les explications. |
| **Groq API** | Un service en ligne qui fait tourner des LLM très vite. On lui envoie un texte, il renvoie la réponse du modèle. Clé gratuite. |
| **Modèle `openai/gpt-oss-20b`** | Le LLM choisi : modèle « open-weight » d'OpenAI hébergé par Groq. Bon en français, rapide, capable de répondre en JSON. |
| **SDK `groq`** | La bibliothèque Python officielle pour appeler Groq (au lieu d'écrire les requêtes HTTP à la main). |
| **RapidFuzz** | Compare deux mots et dit à quel point ils se ressemblent (0 à 100). Sert à tolérer les fautes : « climatisseur » ≈ « climatiseur ». |
| **python-dotenv** | Lit le fichier `.env` qui contient la clé API (secret jamais publié). |
| **FastAPI + Uvicorn** | Transforment le moteur en petit service web : `POST /match`. Optionnel. |
| **pytest** | Lance les tests automatiques. |

### Pourquoi une API distante (Groq) plutôt qu'Ollama ?
Ollama fait tourner un LLM **sur son propre PC** : il faut télécharger un modèle de plusieurs gigaoctets et
avoir une machine assez puissante. Mon PC n'avait pas assez d'espace disque. Groq exécute le modèle sur ses
serveurs : rien à télécharger, réponse en général rapide, et la clé est gratuite. L'énoncé autorise Groq.
Inconvénients assumés : il faut Internet, et il y a des quotas (nombre de requêtes par minute). C'est pour ça
qu'il y a un **mode secours** et un **cache**.

---

## 3. Organisation du projet

```
matching-ai/
├── app/                      ← tout le code du moteur
│   ├── config.py             réglages (modèle, poids du score, seuils), lus dans .env
│   ├── data_loader.py        lit providers.json et les CSV, vérifie qu'ils sont corrects
│   ├── models.py             les « fiches » de données : Provider, Intent, MatchResult...
│   ├── geolocation.py        ★ calcul de la DISTANCE (Haversine) et du score de proximité
│   ├── text_utils.py         nettoyage du texte (accents, majuscules) + comparaison RapidFuzz
│   ├── llm_client.py         ★ INTÉGRATION GROQ : appel, délai max, reprises, cache, mesure des tokens
│   ├── prompts.py            ★ les 2 PROMPTS envoyés au LLM
│   ├── intent_classifier.py  ★ COMPRÉHENSION de la demande (LLM, sinon mode secours)
│   ├── synonyms.py           petit dictionnaire français/darija du mode secours
│   ├── scoring.py            ★ FORMULE DU SCORE
│   ├── matching_engine.py    ★ MOTEUR : filtre, score, classement, cas « aucun »
│   ├── explanation_generator.py ★ EXPLICATIONS par le LLM + vérification anti-invention
│   ├── service.py            assemble tout ; fonctions match() et recommend()
│   └── api.py                API web FastAPI
├── data/providers.json       les 28 prestataires (non modifiés)
├── requests.csv              les 10 demandes d'exemple
├── evaluate.py               ★ calcule la top-1 accuracy sur un CSV
├── main.py                   démo en ligne de commande
├── tests/                    les tests automatiques
├── requirements.txt          bibliothèques à installer
├── .env.example              modèle de fichier .env (valeurs fictives)
├── .gitignore                empêche de publier .env, .venv, le cache
├── README.md                 documentation courte demandée par l'énoncé
└── EXPLICATIONS_FR.md        ce document
```

**Où est quoi ?**
* Le **matching** : `matching_engine.py` (et la formule dans `scoring.py`).
* Le **LLM** : `llm_client.py` (l'appel), `prompts.py` (le texte envoyé), `intent_classifier.py`
  (compréhension) et `explanation_generator.py` (explications).
* La **distance** : `geolocation.py`.
* Les **explications** : `explanation_generator.py`.

Pourquoi autant de petits fichiers ? Chaque fichier a **une seule responsabilité**. Si on veut changer de LLM,
on touche `llm_client.py` ; changer la formule, `scoring.py`. Et on peut tester chaque morceau séparément.

---

## 4. Fonctionnement complet, étape par étape

Exemple : un client à Khezama (lat 35.846, lng 10.606) écrit **« Il y a de l'eau partout dans ma cuisine. »**

### Étape 1 — La demande arrive
Par la ligne de commande (`python main.py "..." --lat 35.846 --lng 10.606`), par l'API (`POST /match`) ou par
Python (`match(texte, lat, lng)`). Le moteur vérifie d'abord que le texte n'est pas vide et que les
coordonnées sont valides.

### Étape 2 — Le LLM comprend le besoin
`intent_classifier.py` envoie à Groq :
* un **prompt système** qui explique la mission, la darija, et donne **la liste exacte des catégories** du
  catalogue avec les descriptions réelles des prestataires ;
* la **demande** du client, entre triples guillemets.

Le LLM répond en JSON, par exemple :
```json
{"probleme": "Fuite ou dégât des eaux dans la cuisine",
 "reformulation": "Le client a de l'eau partout dans sa cuisine, probablement une fuite",
 "categorie": "Plomberie", "categories_secondaires": [],
 "mots_cles": ["fuite", "eau", "canalisation", "évier"],
 "confiance": 0.9, "dans_catalogue": true}
```
(exemple illustratif du format ; la réponse réelle dépend du modèle)

### Étape 3 — Vérification de la catégorie
Le code vérifie que « Plomberie » **existe vraiment** dans `providers.json` (comparaison sans accents ni
majuscules). Si le LLM avait répondu « Vétérinaire », ce serait rejeté → aucune catégorie.
Si la confiance est trop basse (< 0,45) → « aucun prestataire ».

### Étape 4 — Filtrage des prestataires
On garde seulement les prestataires de la catégorie Plomberie : P01, P02, P03, P04.
P03 est **indisponible** : il ne sera pas recommandé (il est seulement signalé à part).

### Étape 5 — Calcul des distances
Pour chaque plombier, `geolocation.py` calcule la distance réelle avec la formule de Haversine :
P02 (Khezama) 0,28 km ; P01 (Sahloul) 1,44 km ; P04 (Msaken) 13,19 km.

### Étape 6 — Calcul des scores
`scoring.py` combine sens (70 %), proximité (20 %), note (10 %). Détail chiffré en section 6.

### Étape 7 — Classement
Tri du plus grand score au plus petit. On garde au maximum 5 prestataires **disponibles**. Ici il n'y en a que 3 :
on en renvoie 3. On n'ajoute jamais un électricien pour « remplir » la liste.

### Étape 8 — Explications
`explanation_generator.py` envoie **en un seul appel** les 3 prestataires au LLM, avec uniquement leurs vraies
données (distance déjà calculée et écrite « 280 m », note écrite « 4,9/5 »). Le LLM renvoie une phrase par
prestataire, par exemple « Plombier spécialisé dans les fuites, à 280 m de chez vous, noté 4,9/5. » Chaque phrase
est **vérifiée** (pas de nombre inventé, pas de mauvais quartier) avant d'être affichée.

---

## 5. Compréhension du français et de la darija

### Mots-clés contre sens
* **Recherche par mots-clés** : on cherche les mots de la demande dans les fiches. « nheb sabbek » → aucun
  mot commun avec « Plombier, canalisations » → échec. « eau partout dans ma cuisine » → le mot « cuisine »
  apparaît chez le menuisier (« cuisine sur mesure ») → **mauvais résultat**.
* **Compréhension sémantique** : on comprend **le sens**. « eau partout » = fuite = plombier. C'est ce que fait le
  LLM : il a appris, sur d'énormes quantités de textes, que ces idées vont ensemble.

### La darija en lettres latines (arabizi)
Les Tunisiens écrivent l'arabe avec des lettres et des chiffres : 3 = ع, 7 = ح, 9 = ق. Exemples :
* « nheb sabbek » = je veux un plombier ;
* « trisien » = électricien ; « dhaw » = électricité/lumière ;
* « el klimatizeur mta3i ma3adech yekhdem » = mon climatiseur ne marche plus ;
* « ysala7 » = réparer ; « n7awel » = déménager (ou « essayer » selon le contexte).

Le prompt rappelle ces conventions et quelques mots fréquents ; le LLM connaît déjà beaucoup de darija
et comprend le mélange « 3andi fuite fil cuisine ».

### Les fautes de frappe
* Le **LLM** les comprend naturellement (« plombié urjent »).
* Le **mode secours** utilise RapidFuzz : il calcule la ressemblance entre deux mots (distance de Levenshtein =
  nombre de lettres à changer). « climatisseur » et « climatiseur » se ressemblent à plus de 85 % → même mot.
  Pour les mots courts (< 5 lettres), on exige l'égalité exacte, sinon « chat » ressemblerait à « chaud ».

### Le mode secours (sans LLM)
Si Groq est en panne ou s'il n'y a pas de clé :
1. on **normalise** le texte (minuscules, sans accents ni ponctuation ; les chiffres de la darija sont gardés) ;
2. on cherche des **indices** dans un petit dictionnaire français/darija (`synonyms.py`) : « sabbek », « fuite »,
   « robinet » → Plomberie ; une expression comme « eau partout » compte double ;
3. on calcule une **confiance** : meilleur / (meilleur + deuxième + 1). Beaucoup d'indices pour une seule
   catégorie = confiance élevée ; indices partagés entre deux catégories = confiance basse.
4. des mots comme « vétérinaire », « chien », « dentiste » signalent une demande **hors catalogue**.

Ce mode est **clairement signalé** (« mode secours, moins performant ») : il ne comprend pas toute la darija,
seulement les mots de son dictionnaire.

---

## 6. Calcul du score

```
score = 100 × ( 0,70 × pertinence + 0,20 × proximité + 0,10 × note/5 )
```

**a) Pertinence (0 à 1)** = 0,9 × catégorie + 0,1 × spécialité
* *catégorie* : 1 si le prestataire est du métier compris, 0,7 si c'est un métier « secondaire » plausible
  (ex. aide aux devoirs : cours particuliers ou garde d'enfants), 0 sinon ;
* *spécialité* : 1 si un mot de la description du prestataire correspond à la demande (ex. « placards »
  pour « nheb nejjar ya3melli placard »), sinon 0.

**b) Proximité (0 à 1)** = 1 / (1 + distance / 5). À 0 km : 1 ; à 5 km : 0,5 ; à 20 km : 0,2.

**c) Note (0 à 1)** = note / 5. Une note de 4,9 donne 0,98.

### Exemple chiffré réel (mode secours, client à Khezama, « il y a de l'eau partout dans ma cuisine »)

| | P01 (Sahloul) | P02 (Khezama) | P04 (Msaken) |
|---|---|---|---|
| Distance | 1,437 km | 0,284 km | 13,191 km |
| Catégorie | 1 | 1 | 1 |
| Spécialité (le mot « eau » est dans « fuite d'eau, chauffe-eau ») | 1 | 0 | 0 |
| Pertinence = 0,9×cat + 0,1×spé | 1,0 | 0,9 | 0,9 |
| Proximité = 1/(1+d/5) | 0,777 | 0,946 | 0,275 |
| Note/5 | 0,80 | 0,98 | 0,96 |
| **Score** | 70 + 15,54 + 8 = **93,54** | 63 + 18,92 + 9,8 = **91,72** | 63 + 5,5 + 9,6 = **78,1** |

Calcul de P01 : 100 × (0,70 × 1,0 + 0,20 × 0,777 + 0,10 × 0,80) = 70 + 15,54 + 8 = 93,54.
Résultat : P01, puis P02, puis P04. P03 aurait 95,03 mais il est **indisponible** : il n'est pas recommandé.
(Avec le LLM, les mots-clés peuvent différer, donc l'ordre P01/P02 peut changer : ils sont très proches.)

### Pourquoi le sens pèse le plus
Un client qui a une fuite veut un plombier, même à 10 km, pas un coiffeur à côté. En plus, on **filtre
avant de noter** : un prestataire hors sujet n'est jamais classé, donc ni la distance ni une note de 5/5 ne
peuvent le repêcher.

### Pourquoi la spécialité pèse peu (≈ 7 points)
N'importe quel plombier sait réparer un robinet. La spécialité sert à départager deux prestataires du même
métier et à distance comparable, pas à faire faire 13 km au client. Au départ je lui avais donné plus de
poids : sur les exemples R01 et R02, cela faisait gagner des prestataires plus loin pour un simple mot
commun. Je l'ai réduite (et je le dis dans le README).

---

## 7. Géolocalisation

La Terre est (presque) une sphère : on ne peut pas mesurer la distance entre deux points GPS avec la règle
de Pythagore sur une feuille plate. La **formule de Haversine** calcule la distance « à vol d'oiseau » le long
de la surface d'une sphère de rayon 6 371 km, à partir des latitudes et longitudes.

Idée simple : on calcule l'écart de latitude et de longitude, on le convertit en un **angle** entre les deux
points vus du centre de la Terre, puis distance = angle × rayon de la Terre.

Vérifications dans les tests : Paris–Londres ≈ 343,5 km ; 1 degré de latitude ≈ 111 km ;
Khezama → P02 ≈ 0,28 km.

Limite : c'est une distance à vol d'oiseau, pas le temps de trajet par la route.

---

## 8. Disponibilité des prestataires

Dans `matching_engine.py`, après le calcul des scores, la liste est coupée en deux :
* **disponibles** → seuls eux forment les recommandations (top 5) ;
* **indisponibles mais pertinents** → listés à part dans `indisponibles_pertinents`, jamais recommandés.

Donc un indisponible ne peut **jamais** être n°1, même s'il a le meilleur score (P03 : 95,03 dans l'exemple).
Si tous les prestataires pertinents sont indisponibles, le statut est `aucun_disponible`.

---

## 9. Demandes sans résultat

« Je cherche un vétérinaire pour mon chat » :
1. Le LLM voit le catalogue (pas de vétérinaire) et répond `"categorie": null`, `"dans_catalogue": false`.
2. Le moteur renvoie `statut: "aucun_prestataire"`, une liste vide et le message
   « Aucun prestataire adapté à cette demande dans notre catalogue ».

Autres protections :
* le LLM invente « Vétérinaire » comme catégorie → rejeté (n'existe pas dans les données) ;
* confiance trop basse (< 0,45, réglable) → aucun prestataire ;
* en mode secours : aucun mot reconnu, ou un mot « hors catalogue » (chien, dentiste, avocat…) avec un indice
  faible → aucun prestataire.

Le système préfère dire « je ne sais pas » plutôt que proposer un plombier pour un chat.

---

## 10. Utilisation du LLM

### Deux appels par demande (au maximum)
1. **Compréhension** (température 0 = réponses stables) : renvoie catégorie, mots-clés, confiance.
2. **Explications** (température 0,2 = un peu de naturel) : **un seul appel** pour tous les prestataires.

`evaluate.py` ne fait que l'appel n°1 (pas besoin d'explications pour mesurer l'accuracy).

### Les données envoyées
Pour les explications, seulement : id, catégorie, description, quartier, distance (déjà formatée par notre code),
note (déjà formatée), disponible. Rien d'autre : le LLM ne peut pas « deviner » une note ou une distance.

### Réponse JSON
On active le **mode JSON** de Groq (`response_format = json_object`) : le modèle doit renvoyer un objet JSON
valide. Le code le lit et vérifie chaque champ (types, valeurs).

### Anti-hallucinations (résumé)
1. Le LLM ne choisit pas les prestataires ; notre formule les classe.
2. Catégorie vérifiée dans le catalogue.
3. Données minimales et chiffres calculés par notre code.
4. Prompt strict : « n'invente rien, recopie la distance et la note ».
5. Contrôle automatique : bon id, aucun nombre inconnu, pas d'autre quartier.
6. Si contrôle raté ou Groq en panne : phrase construite à partir des données, **marquée « secours »**.

### Robustesse
* délai maximum (20 s), **reprises automatiques** (3) en cas d'erreur réseau ou de quota dépassé (429) ;
* **cache** : une même question n'est payée qu'une fois (`.cache/llm_cache.json`) ;
* erreurs Groq traduites en `LLMError` → bascule propre vers le mode secours.

### Mesure du temps et des tokens
Un **token** est un morceau de mot (≈ 4 caractères en moyenne) ; c'est l'unité de facturation et de quota.
Le code chronomètre l'appel (`time.perf_counter()`) et lit dans la réponse de Groq `prompt_tokens` (entrée),
`completion_tokens` (sortie, y compris le « raisonnement » du modèle) et `total_tokens`. Rien n'est estimé.
Ces chiffres s'affichent dans `main.py` (« Mesures LLM »). *Je n'ai pas pu les mesurer moi-même faute de clé
pendant le développement ; ils sont à relever avec la vraie clé avant l'entretien.*

---

## 11. Évaluation

`python evaluate.py requests.csv` :
1. lit le CSV (colonnes vérifiées) ;
2. pour chaque ligne, appelle le moteur avec **seulement** texte, lat, lng ;
3. compare le n°1 proposé à `attendu_top1` (cette colonne ne sert **qu'ici**) ;
4. affiche une ligne par demande (attendu, prédit, score, mode, Correct/Incorrect) ;
5. calcule la **top-1 accuracy** = nombre de n°1 corrects / nombre de demandes.

Exemple : 9 bons n°1 sur 10 → 90 %. Une ligne attendue « AUCUN » (ou vide) est correcte si le moteur ne
propose personne.

**Résultats réels** : en mode secours (sans clé), **10 / 10 = 100 %**. En mode LLM : à lancer avec la clé
(non exécuté pendant le développement). Attention : 10 exemples, c'est peu, et j'ai réglé une partie du score
en les regardant ; c'est pour ça que les tests vérifient aussi des demandes inédites.

---

## 12. Tests

`python -m pytest` lance 78 tests (73 réussis, 5 tests Groq réels ignorés par défaut). Ils n'ont **pas besoin
de clé** : un **faux client LLM** (`tests/conftest.py`) renvoie des réponses écrites à l'avance, ce qui permet de
tester tout le reste du système de façon fiable et gratuite.

| Fichier | Ce qui est vérifié |
|---|---|
| `test_matching.py` | plomberie FR, darija, fautes, mélange, sans nom du métier, électricité, clim ; tri par score ; ≤ 5 résultats ; pas de remplissage artificiel ; données invalides refusées |
| `test_geolocation.py` | Haversine (0 km, Paris–Londres, 1° ≈ 111 km, symétrie), score de proximité |
| `test_availability.py` | P03 indisponible jamais recommandé même à côté du client ; signalé à part ; cas « tous indisponibles » |
| `test_no_match.py` | vétérinaire → rien ; confiance basse → rien ; catégorie inventée rejetée ; 6 demandes hors catalogue en mode secours |
| `test_fallback.py` | 16 demandes **inédites** (darija, fautes, sans mot-clé) comprises par le mode secours |
| `test_llm.py` | 1 seul appel pour les explications ; données envoyées exactes ; nombre inventé rejeté ; mauvais quartier rejeté ; ids inconnus ; panne Groq → secours ; erreurs SDK ; lecture des tokens ; cache |
| `test_evaluate.py` | calcul de l'accuracy, lignes « AUCUN », CSV invalide |
| `test_api.py` | endpoint `/match` et validation des entrées |
| `test_groq_integration.py` | vrais appels Groq (activer avec `$env:RUN_GROQ_INTEGRATION="1"`) |

Limite importante à connaître : avec le faux LLM, on teste **le pipeline**, pas l'intelligence du vrai modèle.
La vraie compréhension par Groq est vérifiée par `test_groq_integration.py` et `evaluate.py` avec la clé.

---

## 13. Limites et améliorations

**Trois limites**
1. Sans Groq, le mode secours est bien moins bon (il ne connaît que son dictionnaire).
2. La comparaison fine besoin ↔ description reste simple (un mot commun = bonus), sans embeddings.
3. Évaluation sur 10 exemples seulement ; distance à vol d'oiseau, pas le temps de trajet.

**Améliorations possibles**
* embeddings multilingues pour comparer le sens de la demande et des descriptions ;
* un jeu de test plus grand (100+ vraies demandes, beaucoup de darija et de cas « aucun ») ;
* JSON en mode « schéma strict » ; horaires réels de disponibilité ; temps de trajet ; retours des clients.

---

## 14. Préparation à l'entretien : questions probables

**1. Comment fonctionne votre moteur ?**
Le LLM comprend la demande et choisit une catégorie du catalogue ; mon code garde les prestataires de ce
métier, disponibles, calcule distance et score, trie et renvoie le top 5 ; puis le LLM explique chaque choix.

**2. Pourquoi un LLM ?**
Pour comprendre le sens : darija, fautes, demandes sans le nom du métier. Une liste de mots-clés ne peut pas
tout prévoir.

**3. Mots-clés ou sémantique : quelle différence ?**
Mots-clés : on cherche les mêmes mots. Sémantique : on comprend l'idée. « Eau partout » ne contient pas
« plombier », mais l'idée est la même.

**4. Comment traitez-vous la darija ?**
Le LLM la comprend ; mon prompt rappelle l'arabizi (3, 7, 9) et quelques mots. En secours, un petit
dictionnaire darija + tolérance aux fautes.

**5. Pourquoi Groq ?**
Gratuit, très rapide, SDK Python officiel, mode JSON, autorisé par l'énoncé.

**6. Pourquoi pas Ollama ?**
Pas assez d'espace disque pour télécharger un modèle. Le code est découplé : changer de fournisseur = changer
`llm_client.py`.

**7. Comment calculez-vous la distance ?**
Formule de Haversine : distance à vol d'oiseau sur la sphère terrestre à partir des coordonnées GPS. Puis
proximité = 1 / (1 + d/5).

**8. Comment évitez-vous les hallucinations ?**
Le LLM ne classe pas ; catégorie vérifiée ; il ne reçoit que les vraies données ; distance et note calculées
par mon code ; chaque phrase contrôlée (id, nombres, quartier) ; sinon phrase de secours signalée.

**9. Et s'il n'y a pas de prestataire adapté ?**
Le LLM renvoie `null` ; ou confiance trop basse ; ou catégorie inventée rejetée → statut « aucun_prestataire »,
liste vide.

**10. Comment calculez-vous la top-1 accuracy ?**
Nombre de demandes où mon n°1 est le prestataire attendu, divisé par le nombre de demandes.

**11. Expliquez la formule de score.**
70 % pertinence, 20 % proximité, 10 % note, sur 100. Et un filtre avant : hors sujet ou indisponible = jamais
recommandé.

**12. Pourquoi 70/20/10 ?**
Le bon métier est la priorité ; la distance compte ensuite (déplacement) ; la note départage (elles sont toutes
entre 4,0 et 4,9). Les poids sont réglables dans `.env`.

**13. Que se passe-t-il si Groq tombe en panne ?**
Le SDK réessaie ; si ça échoue, bascule automatique en mode secours, avec un avertissement visible.

**14. Comment limitez-vous le coût ?**
Un appel de compréhension + un seul appel groupé pour les explications ; effort de raisonnement « low » ;
cache des réponses ; pas d'explications pendant l'évaluation.

**15. Quelles sont les limites ?**
Dépendance au LLM, comparaison fine des descriptions simpliste, évaluation sur 10 exemples.

**16. Comment ajouter une nouvelle catégorie (ex. vétérinaire) ?**
Ajouter les prestataires dans `providers.json` : la catégorie apparaît automatiquement dans le prompt du LLM.
Pour le mode secours, ajouter quelques synonymes dans `synonyms.py`.

**17. Si on vous demande de changer le poids de la distance ?**
`WEIGHT_DISTANCE=0.3` dans `.env` (les poids sont renormalisés), ou la valeur par défaut dans `config.py`.

**18. Pourquoi P03 n'apparaît jamais ?**
Il est indisponible : il est listé à part, jamais dans les recommandations.
