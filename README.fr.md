[English](README.md) | **Français**

# CS-433 Projet 2 - Authentification des copy detection patterns (ML4Science, labo SIP, UNIGE)

EPFL CS-433 Machine Learning, automne 2026 - Projet 2 (ML4Science).

- **Équipe :** Elie Bussod, Gabin Prunet, Antoine Mandly
- **Labo hôte :** groupe Stochastic Information Processing (SIP), Université de Genève - Prof. Slava Voloshynovskiy, mentor Vitaliy Kinakh
- **Rapport :** [`report/report.pdf`](report/report.pdf) (en anglais)

> Traduction du [README anglais](README.md), qui fait foi. Les noms de fichiers, de scripts et de commandes ne changent pas.

## Sommaire
- [Sujet](#sujet)
- [Rapport](#rapport)
- [Installation](#installation)
- [Données](#données)
  - [Jeu Scantrust](#jeu-scantrust)
  - [Jeux SIP Indigo](#jeux-sip-indigo)
  - [Paquet Indigo compact](#paquet-indigo-compact)
  - [Manifestes des images](#manifestes-des-images)
  - [Découpages et prétraitement](#découpages-et-prétraitement)
- [Organisation du repo](#organisation-du-repo)
- [Expériences](#expériences)
- [Bibliothèque](#bibliothèque)
- [Reproduire](#reproduire)
- [Glossaire](#glossaire)
- [Bibliothèques externes](#bibliothèques-externes)
- [Références](#références)

## Sujet
Les copy detection patterns (CDP) sont de petits codes binaires aléatoires imprimés, utilisés contre la contrefaçon : l'impression et le scan les brouillent d'une façon qu'une copie ne peut pas reproduire exactement. Pour vérifier un produit, on capture le code, on le binarise et on le compare à son template secret. Un symbole lu avec la mauvaise couleur s'appelle un flip.

La thèse de doctorat de Joakim Tutt (UNIGE, 2025) modélise cela par le **binary pattern-based channel (BPC)** : la probabilité qu'un symbole flippe ne dépend que de son voisinage 3x3 dans le template (une table de 512 valeurs, le codebook, apprise sur des originaux), et les symboles flippent indépendamment. Son résultat principal : compter les flips seulement sur les symboles qui flippent rarement (le masque de fiabilité) détecte des faux que le simple comptage d'erreurs laisse passer.

**Question : les garanties du modèle BPC tiennent-elles sur des données réelles ?** Nous étudions trois choses, sur deux jeux de données.

1. **Ce que le modèle 3x3 rate.** Avec des impressions répétées du même template, nous mesurons quelle part du bruit prévu par le modèle est en fait reproductible d'une impression à l'autre, et quelle part vient de l'impression ou de la capture. Nous apprenons ensuite des modèles de probabilité de flip avec un contexte plus large (une table 5x5 avec repli, une régression logistique, des arbres boostés) et les comparons à la table 3x3 par log-vraisemblance sur des templates tenus à l'écart. Originaux seulement.
2. **Jusqu'où un seuil tient.** Un seuil est fixé sur des originaux seulement (calibration conforme). Nous mesurons combien d'originaux il rejette quand le scan, le tirage, la session d'impression, l'imprimante ou le téléphone change, et combien d'originaux de la nouvelle condition il faut pour le recalibrer.
3. **Quel test contre quel attaquant.** Nous réévaluons les scores de la thèse à des points de fonctionnement fixés, avec des intervalles de confiance. Nous testons un mécanisme simple : un faux est l'estimation du template par l'attaquant, imprimée une deuxième fois, donc son profil d'erreurs se prédit à partir du codebook des originaux. Les classifieurs supervisés, qui voient des faux, sont donnés comme références oracle.

Deux jeux de données, deux rôles :
- les **jeux SIP Indigo** (les données de la thèse) pour mesurer : impressions et scans répétés, trois sessions, deux imprimantes, deux téléphones, 1440 templates ;
- le **jeu Scantrust** comme jeu indépendant, et le seul avec une attaque par moyennage (l'attaquant combine 50 impressions du même code).

Règles que nous suivons :
- rien n'est choisi sur les données de test : seuils, hyperparamètres et choix de modèles viennent de la calibration, de la validation ou des sous-ensembles de développement ;
- toutes les images d'un template restent dans le même bloc, et un codebook ne note jamais un template sur lequel il a été appris ;
- le défenseur n'a pas de faux : les seuils n'utilisent que des originaux, et les méthodes entraînées avec des faux sont étiquetées oracle ;
- chaque taux de fausse acceptation est donné avec le taux de rejet d'originaux réalisé et un intervalle de confiance à 95 % ;
- les faux des sous-ensembles de test ne sont ouverts qu'une fois, après le gel des méthodes.

## Rapport
Le rapport est [`report/report.pdf`](report/report.pdf) (format IEEE, en anglais), écrit dans [`report/report.tex`](report/report.tex). Ses figures (`report/figures/`), sa Table 1 (`report/table1.tex`) et chaque chiffre qu'il cite (`report/numbers.md`) sont produits à partir des fichiers de résultats par les scripts de `experiments/` (voir [Reproduire](#reproduire)).

## Installation
Python 3.11. Cloner avec tout l'historique, puis installer :
<!--
Pourquoi tout l'historique : pas un ZIP, pas `--depth 1` : les scripts de l'étape de test vérifient que le `freeze_commit` de leur config est un commit du repo.
-->
```bash
git clone https://github.com/ElieBsd/ML-2026-Project2
cd ML-2026-Project2
uv venv --python 3.11 .venv      # ou : python3.11 -m venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"  # ou : pip install -e ".[dev]"
pytest
```
Testé sous macOS (Apple M2), CPU seulement. `pytest` lance 532 tests en environ 3 minutes sur l’Apple M2, environ 10 minutes sur une machine à 2 cœurs ; il ne demande aucune donnée, mais un clone git (quelques tests lisent le commit courant).
<!--
Testé sous macOS (Apple M2) et sous Linux x86_64, CPU seulement. Sous Linux, la roue `torch` par défaut tire environ 3 Go de bibliothèques CUDA dont ce projet ne se sert jamais ; pour les éviter, installer avec `uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu` (cela donne `torch==2.15.0+cpu` ; les tests passent avec elle sous Linux x86_64).
-->

## Données
Les deux jeux sont sous licence [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (pas d'usage commercial, pas d'œuvre dérivée). Ils ne peuvent pas être redistribués et **ne sont pas dans ce repo**. Tout va dans `dataset/`, listé dans `.gitignore` avec `*.zip`.

Un seul script télécharge tout. Pas de compte, pas de jeton, seulement la bibliothèque standard :

```bash
python scripts/download_data.py --list      # ce que contient chaque groupe
python scripts/download_data.py scantrust   # un ou plusieurs groupes
python scripts/download_data.py all         # tout, environ 44 Go
```

Les téléchargements reprennent où ils se sont arrêtés, et les fichiers déjà présents sont sautés.

| Groupe | Source | Contenu | Taille |
|---|---|---|---|
| `scantrust` | Kaggle | Jeu Scantrust : 5000 templates imprimés une fois avec quatre sortes de faux (`unique_cdp`), 50 templates imprimés 50 fois avec des faux (`batch_cdp`) | 0,5 Go |
| `mobile` | Yareta | Indigo 1x1 mobile 2023 : 1440 templates, originaux et faux, iPhone 12 Pro et Samsung Galaxy Note 20 Ultra, 6 prises chacun (le jeu de la thèse) | 9,4 Go |
| `scanner` | Yareta | Indigo 1x1 base 2021 à 2400 dpi : 720 templates, originaux de deux imprimantes (HPI55, HPI76), quatre sortes de faux, templates estimés | 4,6 Go |
| `variability` | Yareta | Indigo 1x1 variabilité 2022, papier InvercoteG : les mêmes templates imprimés à nouveau (10 tirages sur HPI55, 3 sur HPI76) et les autres sessions d'impression des deux imprimantes | 29,3 Go |

Avec le seul groupe `scantrust`, seules les expériences marquées **S** dans [Expériences](#expériences) tournent. Les autres demandent les trois groupes Indigo.

### Jeu Scantrust
https://www.kaggle.com/datasets/scantrust/copy-detection-pattern-dataset

Le script télécharge le zip public et le décompresse dans `dataset/unique_cdp/` et `dataset/batch_cdp/` (28550 fichiers PNG).

Citation : E. Khermaza, I. Tkachenko, J. Picard, "Can Copy Detection Patterns be copied? Evaluating the performance of attacks and highlighting the role of the detector", IEEE WIFS 2021.

À la main, si le script échoue : se connecter à Kaggle, cliquer sur **Download** > **Download dataset as zip**, mettre `archive.zip` à la racine de ce repo et le décompresser là.

### Jeux SIP Indigo
https://yareta.unige.ch/archives/2eab9a72-dd60-4a5f-ba95-0144cc2983aa (doi:[10.26037/yareta:hof52wzycncgvkkhm4nd7ta3ma](https://doi.org/10.26037/yareta:hof52wzycncgvkkhm4nd7ta3ma), R. Chaban et S. Voloshynovskiy, Université de Genève, 2023).

Le groupe SIP publie toutes ses données CDP en une seule archive publique de 123 Go, dont nous n'utilisons qu'une partie. Le script lit l'index du zip distant par requêtes HTTP partielles (range) et récupère les fichiers choisis dans `dataset/sip_yareta/`. Chaque fichier est vérifié par son CRC. Les fichiers restent zippés et sont lus directement dans les zips.

À la main, si les requêtes partielles cessent de marcher : télécharger l'archive depuis la page ci-dessus et décompresser les mêmes dossiers dans `dataset/sip_yareta/`.

### Paquet Indigo compact
Les expériences n'utilisent que des images binarisées, donc les zips Indigo sont transformés une fois en un paquet compact d'environ 0,5 Go :

```bash
python scripts/make_compact.py              # lit dataset/sip_yareta/, écrit dataset/indigo_compact/
```

Un fichier `.npz` par tirage et passage au scanner, par téléphone et série de prises, et par ensemble de templates. Chacun contient les images binarisées 228x228 (Otsu par image, puis vote majoritaire 3x3 pour les scans), le score `pcor`, le niveau de gris moyen et le seuil d'Otsu. Par défaut, `pcor` reste à NaN pour les faux des templates de test, pour qu'aucun score ne soit calculé dessus avant le gel des méthodes. Le paquet est sous la même licence que les données : il n'est ni versionné ni redistribué.
<!--
`--test-pcor` le remplit (`python scripts/make_compact.py --test-pcor --overwrite --only "*fake*"` sur un paquet déjà construit). Les méthodes ont été gelées le 2026-11-24 et l'étape de test lancée le 2026-11-25 : utiliser `--test-pcor` pour reproduire l'étape de test. `cdpbpc.io.load_compact` lit un fichier ; avec `stage="dev"`, il ne renvoie que les faux des templates de développement (1 à 288).
-->

### Manifestes des images
```bash
python scripts/make_manifest.py             # écrit dataset/manifest.csv et dataset/manifest_indigo.csv
```

Une ligne par image : template, original ou faux, attaque, session, tirage, passage au scanner ou série de prises, etc. Les expériences choisissent leurs images en filtrant ces tables (`cdpbpc.io.read_manifest`). Le premier lancement d'une expérience écrit aussi, dans `dataset/cache/`, les comptes par pattern de chaque fichier de données (environ 75 Mo) ; chaque fichier du cache est vérifié contre le hash de son fichier de données et refait s'il a changé.

### Découpages et prétraitement
Détails et constantes : `src/cdpbpc/io.py` (lecture, binarisation, coupe de développement) et `src/cdpbpc/splits.py` (blocs).
- **Binarisation.** Indigo : seuil d'Otsu par image, puis vote majoritaire 3x3 pour les scans ; les prises au téléphone sont seulement seuillées. Scantrust : chaque scan de 208x208 est seuillé par un seuil d'Otsu global, puis chacun des 52x52 symboles prend la majorité de ses 4x4 pixels. Les symboles du bord du template sont laissés hors des comptes.
- **Développement et test.** Les seuls faux lus avant le gel des méthodes sont ceux des templates de développement : Indigo 1-288 (les deux premières pages de 144), unique_cdp 3551-4000, et le groupe 0 de batch_cdp (ses 10 premiers templates). Faux de test : Indigo 289-1440 (téléphones) et 289-720 (scanner), unique_cdp 4001-5000, groupes 1-4 de batch_cdp. Les originaux peuvent être lus à toute étape.
- **Blocs** (toutes les images d'un template dans un seul bloc ; voir [Glossaire](#glossaire)). Indigo, étape de test : E = 50 et M = 150 originaux tirés parmi les templates 1-288 ; la plage de test est coupée en deux moitiés, et le seuil de chaque moitié est fixé sur les originaux de l'autre (conforme croisé). unique_cdp : E = 50, M = 500, S = 1000 et 1000 originaux de test tirés parmi les templates 1-3500, 20 tirages ; les faux sont jugés sur les templates 4001-5000. batch_cdp : 5 groupes de 10 templates ; le groupe de test g prend son codebook dans le groupe 0 (une impression par template et par feuille, 50 images), M dans le groupe suivant et S dans les deux autres.
- **Oracles supervisés.** La régularisation C de la régression logistique est choisie par validation croisée à 5 plis groupés par template ; la variante du CNN a été choisie sur les templates de développement.

## Organisation du repo
```
configs/            une config YAML par expérience, au nom de son script
experiments/        un script par expérience, écrit dans results/ et les figures ; scripts qui dessinent figures et tables
src/cdpbpc/         bibliothèque (voir « Bibliothèque » plus bas)
scripts/            téléchargement des données, paquet compact, manifestes, reproduction
tests/              pytest
published_results/  les fichiers de résultats derrière chaque chiffre, figure et table du rapport
results/            sorties des lancements (non versionné)
dataset/            données Scantrust et SIP (non versionné)
report/             rapport LaTeX, figures générées, Table 1 et report/numbers.md
references/         description du projet et thèse
```

Les noms suivent une règle : la config `configs/<nom>.yaml`, le script `experiments/<nom>.py`, le fichier de résultats `results/<nom>_<hash>.json` et le champ `"experiment"` qu'il contient portent le même nom. Le hash est formé des 8 premiers caractères du SHA-1 du texte de la config : un fichier de résultats dit toujours quelle config l'a écrit. Un résultat sur les faux de test finit par `_test.json`.

## Expériences
Données : **S** = Scantrust (0,5 Go) ; **S+M+Sc** = Scantrust, Indigo mobile et scanner (environ 14,5 Go) ; **all** = avec en plus les données de variabilité Indigo (environ 44 Go). Durée : durée du lancement, sur un MacBook à puce Apple M2 (8 cœurs, 8 Go de mémoire), CPU seulement ; plusieurs fois plus long sur une petite machine. Noms des scores, des blocs et des attaques : voir [Glossaire](#glossaire).

| Script et config | Dans le rapport | Question | Fichier publié | Données | Durée |
|---|---|---|---|---|---|
| `sanity_checks` | Données | Les faits sur lesquels nous nous appuyons tiennent-ils sur les données (identité des templates, doublons, taux de flip, structure des pages) ? | - | all | - |
| `noise_sources` | Ce que le modèle 3x3 rate, Fig. 1a | Quelle part du bruit de flip est reproductible d'une impression à l'autre, et d'où vient-il ? | `noise_sources_46af6de4.json` | all | 36 min |
| `noise_sources_no_frame` | même section, une valeur | L'effet d'image sur Scantrust vient-il du cadre noir des templates ? | `noise_sources_no_frame_c700a9ec.json` | S | 4 min |
| `flip_models` | même section, Fig. 1b | Un contexte plus large (table 5x5, régression logistique, arbres boostés) prédit-il mieux les flips que la table 3x3 sur des templates tenus à l'écart ? | `flip_models_5d790c8a.json` | all | 21 min |
| `threshold_transfer` | Un seuil ne vaut que pour la capture où il a été fixé, Fig. 2 | Un seuil fixé sur des originaux tient-il encore quand le scan, le tirage, la session, l'imprimante ou le téléphone change, et combien d'originaux faut-il pour le refaire ? | `threshold_transfer_0e700071.json` | all | 1 min |
| `threshold_transfer_fakes` | même section | Les mêmes transferts, avec les faux, dans la seule session qui en a. | `threshold_transfer_fakes_6d73497b_test.json` | all | < 1 min |
| `session_change` | même section | Les originaux d'une autre session sont-ils pris pour des faux (avec une régression logistique entraînée sur des faux de développement comme référence oracle) ? | `session_change_b31c53db.json` | all | < 1 min |
| `fake_free_detection` | Quel test contre quel attaquant, Table 1 | Que valent les scores de la thèse à des points de fonctionnement fixés, avec un seuil fixé sur des originaux seulement ? | `fake_free_detection_9cf8e64f_test.json` | S+M+Sc | < 1 min |
| `two_pass_prediction` | même section, Fig. 3 | Peut-on prédire le profil d'erreurs d'un faux sans aucun faux, comme un template estimé par l'attaquant et imprimé une deuxième fois ? | `two_pass_prediction_da8d244e_test.json` | S+M+Sc | < 1 min |
| `supervised_oracle` | même section, Table 1 (oracle) | Que vaut un classifieur entraîné sur de vrais faux (régression logistique, référence seulement) ? | `supervised_oracle_22649601_test.json` | S+M+Sc | < 1 min |
| `cnn_oracle` | même section, Table 1 (oracle) | Un petit CNN entraîné sur de vrais faux fait-il mieux (référence seulement) ? | `cnn_oracle_eb06c1da_test.json` | S+M+Sc | environ 10 h |
| `averaging_likelihood_ratio` | Table 1 (rapport de vraisemblance, attaquant qui moyenne) | Un test du rapport de vraisemblance construit sans faux attrape-t-il l'attaquant qui moyenne 50 impressions ? | `averaging_likelihood_ratio_3f59ea51_test.json` | S | 1 min |
| `best_of_three` | Table 1 (meilleure de trois prises) | Garder la meilleure de trois prises au téléphone réduit-il les fausses acceptations ? | `best_of_three_9ab82b5b_test.json` | S+M+Sc | < 1 min |
| `context_mask` | Table 1 (masque, contexte 5x5) | Un masque de fiabilité tiré d'un contexte 5x5 bat-il le masque 3x3 sur les mêmes positions ? | `context_mask_1224833c_test.json` | S+M+Sc | 2 min |
| `announced_tests` | Quel test contre quel attaquant (tests appariés) | Les six tests appariés et trois prédictions écrits avant l'étape de test. | `announced_tests_7296d483.json` | aucune | secondes |
| `mu_ablation` | - | De combien les résultats de la distance de Hamming masquée bougent-ils avec son seuil mu (données de développement seulement, rien n'en est choisi) ? | - | S+M+Sc | - |
| `fig1`, `fig2`, `fig3`, `table1`, `report_numbers` | Figures 1-3, Table 1, `report/numbers.md` | Dessinent les figures et les tables à partir des fichiers de résultats. | - | aucune | secondes |

Lancer une expérience seule, depuis la racine du repo :
```bash
python -m experiments.noise_sources --config configs/noise_sources.yaml
```
Les scripts qui lisent des faux prennent aussi `--stage dev` (faux de développement seulement, sans risque à tout moment) ou `--stage test` (une seule fois, voir [Reproduire](#reproduire)). Les commentaires d'une config sont gelés avec ses résultats : le nom du fichier de résultats est le hash du texte de la config, donc une config ne se modifie jamais après son lancement. Ce tableau dit quelle figure ou quelle table chaque config alimente.

## Bibliothèque
| Module | Contenu |
|---|---|
| `cdpbpc.binarize` | Binarisation d'une image capturée en un template binaire estimé |
| `cdpbpc.patterns` | Index vectorisé des patterns 3x3 |
| `cdpbpc.codebook` | Codebook P_b(omega) du modèle BPC : probabilité de flip de chacun des 512 patterns |
| `cdpbpc.counts` | Par image, nombre d'erreurs et d'occurrences de chaque pattern, l'entrée de tous les scores fondés sur le codebook |
| `cdpbpc.context` | Modèles de probabilité de flip avec un contexte plus large que 3x3 |
| `cdpbpc.scores` | Scores d'authentification, orientés « grand = suspect » |
| `cdpbpc.calibrate` | Seuils fixés sur des originaux seulement (conforme, recalibration) |
| `cdpbpc.metrics` | Taux d'erreur, intervalles de confiance et tests appariés |
| `cdpbpc.splits` | Blocs de templates |
| `cdpbpc.diagnostics` | Diagnostics du modèle BPC sur les originaux |
| `cdpbpc.simulate` | Tirages sous le modèle BPC sur des templates donnés (référence nulle des diagnostics) |
| `cdpbpc.two_pass` | Profil de flips d'un faux prédit sans aucun faux |
| `cdpbpc.io` | Lecture des images SIP Indigo, du paquet compact et des manifestes |
| `cdpbpc.plotting` | Couleurs et style communs des figures du rapport |
| `cdpbpc.baselines.supervised` | Détecteurs supervisés entraînés sur de vrais faux (références oracle seulement) |
| `cdpbpc.baselines.cnn` | Petit réseau convolutif entraîné sur de vrais faux (référence oracle seulement) |

## Reproduire
Les deux façons partent du clone avec son environnement installé (voir [Installation](#installation)), les commandes se lançant depuis la racine du repo.

**Sans données : figures, Table 1 et chiffres du rapport.** Les fichiers de résultats publiés suffisent :
```bash
bash scripts/reproduce.sh --without-data
```
Il copie `published_results/*.json` dans `results/` (il s'arrête si un fichier du même nom y est différent), redessine les trois figures (et les deux panneaux de la Fig. 1 en fichiers séparés), `report/table1.tex` et `report/numbers.md`, et vérifie avec git que `report/table1.tex` et `report/numbers.md` sont les fichiers versionnés, octet pour octet. Quelques secondes. Les figures sont redessinées à partir des mêmes chiffres, avec une date de création fixe<!-- (`SOURCE_DATE_EPOCH=0`) --> ; leurs octets sont ceux des PDF versionnés sous macOS (Apple M2), pas sous Linux, où la mise en page du texte bouge de quelques pixels. Le script le dit et n'échoue pas pour autant ; `git checkout -- report/figures` remet les figures versionnées.

**Avec données : tous les fichiers de résultats.** D'abord télécharger les données (environ 44 Go, voir [Données](#données)) :
```bash
python scripts/download_data.py all
```
Puis tout lancer :
```bash
bash scripts/reproduce.sh               # environ 1 h 10 min sur un portable Apple M2
bash scripts/reproduce.sh --with-cnn    # avec l'oracle CNN, environ 10 h de plus
```
Ce que fait le script, dans l'ordre, en s'arrêtant à la première erreur :
1. construit le paquet Indigo compact avec le `pcor` des faux de test (`scripts/make_compact.py --test-pcor`, quelques minutes ; les fichiers déjà construits sont gardés, et un fichier de faux construit sans le `pcor` de test arrête le script) et les manifestes des images (`scripts/make_manifest.py`) ;
2. lance les expériences sur les originaux : `noise_sources`, `noise_sources_no_frame`, `flip_models`, `threshold_transfer`, et `session_change` (originaux, et faux de développement pour sa référence oracle) ;
3. lance l'étape de test, chacune avec `--stage test` : `fake_free_detection`, `two_pass_prediction`, `supervised_oracle`, `averaging_likelihood_ratio`, `best_of_three`, `context_mask`, `threshold_transfer_fakes` (et `cnn_oracle` avec `--with-cnn`) ;
4. lance `announced_tests`, qui lit les résultats de test ;
5. compare chaque fichier de résultats à sa copie dans `published_results/` (`scripts/compare_results.py`) ;
6. redessine les figures, la Table 1 et `report/numbers.md` à partir des nouveaux fichiers de résultats (sans `--with-cnn`, les lignes CNN de la Table 1 viennent du résultat CNN publié).

À quoi s'attendre : chaque fichier de résultats est identique à sa copie publiée, sauf les champs `git` (commit du lancement) et `seconds` (sa durée), qui ne font que tracer le lancement. Quelques fichiers publiés notent les noms des fichiers qu'ils ont lus (`sources` de `announced_tests`, la référence logistique de `cnn_oracle`) : le script les laisse hors de la comparaison. Sur une autre machine, les derniers chiffres de quelques valeurs peuvent différer ; la comparaison les accepte et liste tout écart plus grand.

Remarques :
- L'étape de test a été lancée une seule fois, après le gel des méthodes le 2026-11-24 (commit `7ea1d7b`) : le 2026-11-25, et le 2026-12-05 pour le CNN. Un lancement `--stage test` refuse de démarrer si son `_test.json` existe déjà : partir d'un `results/` vide.
- Les seeds sont fixées dans chaque config.

<!--
Remarques complètes (gel, prédictions, renommage du 2026-12-08, fichiers modifiés après le test, CNN), visibles dans le source de ce fichier :

- L'étape de test a été lancée une fois, après le gel des méthodes (`freeze_commit` dans chaque config) : gel le 2026-11-24 (commit `7ea1d7b`), lancement le 2026-11-25, et le 2026-12-05 pour le CNN, au commit donné par le champ `git` de chaque `_test.json`. Un lancement `--stage test` refuse de démarrer si son `_test.json` existe déjà : partir d'un `results/` vide.
- Les scripts vérifient seulement que `freeze_commit` est un commit du repo. Ce qui a changé entre le gel et le lancement du test se lit avec `git diff 7ea1d7b d9b576a` : des configs seulement, à savoir le champ `freeze_commit` de sept configs et le champ `union` de `averaging_likelihood_ratio`, fixé par sa règle sur les données de développement.
- Les prédictions de chaque config sont jugées telles qu'elles sont écrites. Celles de `announced_tests` sont entrées dans git avec `7ea1d7b` (2026-11-24), avant l'étape de test (`d9b576a`, 2026-11-25). Plusieurs configs disent « written down on 2026-11-10 » : le document auquel elles renvoient n'est pas dans ce repo. Ce que montre git : les prédictions et règles de décision des autres configs apparaissent avec leur script, du 2026-11-20 au 2026-11-24, avant le gel ; la prédiction de `session_change` apparaît le 2026-11-29, après les résultats de transfert : la lire comme un contrôle, pas comme une prédiction.
- Les expériences ont été renommées le 2026-12-08 (commit `3e5daac`), et les fichiers de résultats publiés avec elles, leur champ `experiment` réécrit ; aucun chiffre n'a changé (dans ce commit, le diff de `report/table1.tex` et de `report/numbers.md` change des noms de fichiers et ajoute les lignes du contrôle sans le cadre, mais aucune valeur existante). Au commit du champ `git` d'un fichier de résultats, son script porte son ancien nom. Le texte de deux configs a changé avec le renommage (`threshold_transfer_fakes`, `cnn_oracle`) : le hash du nom de ces deux fichiers est celui de la config actuelle, pas celui du lancement.
- Après l'étape de test, cinq fichiers gelés avec les méthodes ont été modifiés une fois encore, d'une façon qui ne peut déplacer aucun chiffre. `src/cdpbpc/splits.py` : la docstring de `batch_fold` disait que le bloc E n'était pas listé dans `"blocks"`, alors que le code le liste ; seule la docstring a changé. `scripts/download_data.py` : le script refuse maintenant de tourner sans nom de groupe (il téléchargeait alors les 44 Go) et son dernier message donne la commande `make_compact.py --test-pcor` dont l'étape de test a besoin ; il ne prend part à aucun calcul. `tests/test_calibrate.py`, `tests/test_scores.py`, `tests/test_two_pass_prediction.py` : deux tests et une variable ont été renommés, parce que leurs noms renvoyaient à des documents absents de ce repo ; ce qu'ils vérifient n'a pas changé. Vérifié après la modification : les 529 tests passent ; `bash scripts/reproduce.sh --without-data` redonne la Table 1 et le `report/numbers.md` versionnés ; `threshold_transfer` et `session_change` redonnent leurs fichiers de résultats publiés, et l'étape de développement de `fake_free_detection`, `two_pass_prediction`, `supervised_oracle`, `averaging_likelihood_ratio`, `best_of_three`, `threshold_transfer_fakes` et `context_mask` donne les mêmes fichiers de résultats qu'avant la modification. `git diff 7ea1d7b HEAD -- src/cdpbpc/splits.py scripts/download_data.py` montre exactement ces changements.
- Le CNN n'est pas dans le chemin rapide. Son étape de test entraîne 48 réseaux à partir de zéro (la variante choisie, 3 seeds, chaque jeu d'entraînement), environ 10 h sur le CPU d'un portable Apple M2 (4 threads). Son étape de développement, qui a choisi la variante écrite dans `configs/cnn_oracle.yaml`, a entraîné des réseaux pendant environ 21 h et n'est pas nécessaire pour reproduire le test. Avant de recharger un réseau sauvegardé, `cnn_oracle` vérifie le hash de son propre code et de `cdpbpc.baselines.cnn`. Les 48 réseaux ne sont pas publiés : `cnn_oracle.py` a changé avec le renommage du 2026-12-08, donc les fichiers sauvegardés ne passent plus ce contrôle, et ils ne servent qu'à une référence oracle. Le champ `seconds` de son fichier de résultats (11339) ne compte que la dernière reprise du lancement.
- Les fichiers de résultats de l'étape de développement ne sont pas publiés. Deux choix y ont été lus : la variante du CNN (`chosen` dans `configs/cnn_oracle.yaml`, environ 21 h pour la refaire) et la décision de la règle écrite dans `context_mask` ; les deux se refont avec `--stage dev`.
- La bibliothèque a des tests unitaires ; les deux plus longs scripts d'expérience, `noise_sources` et `flip_models`, sont couverts par les fonctions de la bibliothèque qu'ils appellent et par la comparaison avec `published_results/`.
- Les seeds sont fixées dans chaque config et dérivées des noms des conditions, jamais des noms de fichiers : renommer un script ne change aucun chiffre.
-->

## Glossaire
- **Flip** : un symbole lu avec la mauvaise couleur. **Pattern** : le voisinage 3x3 d'un symbole dans le template (512 patterns). **Codebook** P_b : la probabilité de flip de chaque pattern, apprise sur des originaux (bloc E). **Pattern fiable** : P_b <= mu = 0.01.
- **Session** : une session d'impression d'une imprimante (les sessions ont été imprimées à des moments différents). **Tirage** (print run) : une impression de tout l'ensemble de templates dans une session. **Passage au scanner** (scan run), **série de prises** (capture run) : un passage des mêmes impressions au scanner ou au téléphone.
- **Blocs** de templates (`cdpbpc.splits`) : **E** apprend le codebook, **M** la moyenne et la covariance du score de Mahalanobis par classes, **S** fixe le seuil (originaux seulement), **V** est le bloc de développement (les seuls faux lus avant le gel des méthodes), **T** le bloc de test. `T_a`, `T_b` : les deux moitiés de la plage de test Indigo, chacune jugée avec le seuil fixé sur l'autre. `T_orig` : originaux de test de unique_cdp. `V_U`, `T_U` : templates de développement et de test de unique_cdp (3551-4000, 4001-5000). Sessions `U` et `B` : unique_cdp et batch_cdp.
- **Faux Indigo** : les faux `EHPI55` (`EHPI76`) sont faits à partir de l'estimation d'un template par l'attaquant, lue sur un original imprimé sur HPI55 (HPI76). `base_fake_HPI76_EHPI55`, ou `f76/55`, est cette estimation réimprimée sur HPI76 : imprimante du faux d'abord, imprimante de l'original estimé ensuite.
- **Attaques Scantrust**, telles que nous lisons Khermaza et al. (2021) : l'attaquant estime le template binaire à partir du scan d'un original, puis imprime l'estimation. `otsu` : seuil d'Otsu global ; `otsu+unsharp` : masque flou (unsharp masking), puis Otsu ; `deep` : un réseau de neurones à goulot (bottleneck) ; `deep+unsharp` : masque flou, puis le réseau. Dans batch_cdp, l'attaque est combinée au moyennage : chacune des 50 impressions d'un template est scannée et binarisée, puis chaque symbole prend le vote majoritaire. Dans batch_cdp, le dossier `deep` contient les mêmes scans que `otsu` et n'est pas utilisé.
- **Scores** (orientés « grand = suspect ») : `hamming` (part des symboles mal lus), `centered_z` (flips moins leur espérance sous le codebook, divisés par son écart-type), `pcor` (moins la corrélation de Pearson entre le template et l'image en niveaux de gris), `pll` (moins la log-vraisemblance de la lecture sous le codebook), `masked_hamming` (distance de Hamming sur les patterns fiables seulement), `binned_mahalanobis` (test bilatéral sur quatre classes de P_b), `lrt_vote` (rapport de vraisemblance contre l'attaquant qui moyenne). Trois prises au téléphone : `min3` (plus petit score des trois), `pooled` (flips des trois prises comptés ensemble, la règle de la thèse), `single` (première prise seulement).
- **Oracle** : une méthode entraînée avec des faux ; une référence, pas un test qu'un défenseur sans faux pourrait déployer.
- **H1a-H1e** (clés de `noise_sources` et `flip_models`) : cinq prédictions sur les originaux. H1a : ρ entre impressions au-dessus de 0.15 (borne basse de son intervalle au-dessus de 0.10). H1b : un contexte 5x5 gagne au moins 5 % de log-loss et réduit ρ d'un tiers. H1c : la part du bruit propre à une impression dépasse 0.10. H1d : l'effet d'image dépasse 3 fois le bruit binomial sur Indigo, 1.1 fois sur Scantrust. H1e : la dispersion de la carte des positions sur les patterns fiables reste sous 1 point.
- `deff` : design effect (effet de grappe), combien de fois la variance d'un taux sur les 50 faux d'un template de batch_cdp dépasse celle de 50 images indépendantes.

## Bibliothèques externes
Les versions sont fixées dans `pyproject.toml`.

| Bibliothèque | Version | Sert à |
|---|---|---|
| NumPy | 2.4.6 | tableaux, comptes par pattern, tous les scores |
| SciPy | 1.17.1 | tests statistiques (binomial exact, Wilcoxon), intervalles de Clopper-Pearson |
| scikit-learn | 1.9.1 | régression logistique et arbres boostés (`HistGradientBoostingClassifier`) |
| scikit-image | 0.26.0 | seuil d'Otsu |
| pandas | 3.1.1 | manifestes des images |
| Matplotlib | 3.11.2 | figures |
| PyTorch | 2.15.0 | le petit CNN oracle |
| Pillow | 13.0.0 | lecture des images PNG et TIFF |
| PyYAML | 6.0.3 | configs |
| pytest, Ruff | 9.2.0, 0.17.4 | tests, lint et format |

## Références
La liste complète des travaux cités est dans la section References du rapport ([`report/report.pdf`](report/report.pdf)). Ci-dessous, les documents fournis dans `references/` et l'article qui décrit le jeu Indigo.

- `references/project2_description.pdf` - description officielle du Projet 2 de CS-433 (automne 2026).
- `references/Tutt_2025_PhD_thesis_CDP.pdf` - J. Tutt, *Un modèle mathématique d'impression et d'imagerie pour l'authentification des codes de détection de copie*, thèse de doctorat, Université de Genève, 2025. doi:[10.13097/archive-ouverte/unige:192628](https://doi.org/10.13097/archive-ouverte/unige:192628). Sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ; redistribuée sans modification.
- R. Chaban et al., "Printing variability of copy detection patterns", IEEE WIFS 2022 - décrit le jeu Indigo de variabilité.
