# FluvioRestore V22

**Logiciel de prédiagnostic pour la restauration écologique et hydromorphologique des cours d'eau**  
**Exploratory software for ecological river restoration**

[Ouvrir FluvioRestore / Open FluvioRestore](https://fluviorestore.streamlit.app)

Développé par Arthur ROCA dans le cadre du Master 2 Sciences de l'eau. FluvioRestore succède à HydroRestore. Version candidate à la diffusion publique ; pas de validation terrain indépendante à ce stade.

## Fonctionnalités

- Comparaison de profils avant/après, atelier de restauration et volumes de terrassement indicatifs.
- Hydraulique 1D permanente : hauteur normale et lignes d'eau fluviales par pas standards ; rugosités, apports et conditions aval.
- Hydrologie, mobilité des sédiments et capacités potentielles de transport (MPM, Wong-Parker, Engelund-Hansen dans leurs domaines de sélection).
- Cartographie SIG, profils géoréférencés, chaînage et export GeoJSON.
- Calage exploratoire, incertitudes, contrôle qualité, comparaison externe et exports JSON, CSV, Excel, PDF et ZIP.

## Démarrage / Getting started

1. Ouvrir le guide de démarrage, télécharger un exemple fictif ou créer un nouveau projet.
2. Remplacer les profils synthétiques par des levés topographiques et bathymétriques dans un référentiel commun.
3. Choisir le mode Expert pour l'hydraulique avancée et les sédiments. Configurer Q, les conditions aval et les rugosités avant de calculer.
4. Vérifier les avertissements et comparer les résultats à des observations indépendantes. Sauvegarder le JSON et recalculer à la réouverture.

English navigation and a getting-started guide are available. Detailed scientific modules, data column names and reports remain in French. Use the synthetic sample projects to explore the workflow; they are not field data.

## Installation locale

Dans le dossier `HydroRestore_public` (nom historique conservé pour le déploiement) :

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Les deux fichiers Python doivent être mis à jour ensemble. Le schéma JSON historique reste pris en charge.

## Tests et limites

```bash
python -c "from hydrorestore_core import all_tests20; r=all_tests20(); print(r.to_string(index=False)); assert r.Réussi.all()"
```

Le modèle ne calcule pas la propagation transitoire des crues, les ressauts hydrauliques, l'évolution du fond ou une réponse biologique. Les capacités de transport sont des estimations potentielles, non des flux observés. Les tests synthétiques ne démontrent pas une précision sur le terrain. La comparaison HEC-RAS et les mesures réelles restent à réaliser.

Références : [USACE HEC-RAS](https://www.hec.usace.army.mil/software/hec-ras/), [Hub'Eau](https://hubeau.eaufrance.fr/), [IGN Géoplateforme](https://data.geopf.fr/). Les références de méthode et les hypothèses détaillées figurent dans la documentation de l'application.

## Données, retours et réutilisation

Sur l'application publique, le traitement s'effectue sur l'hébergement Streamlit et les données de projet sont conservées dans la session. Ne pas importer de données confidentielles ou personnelles ; conserver les sauvegardes JSON localement. Les fonds cartographiques et Hub'Eau sont des services externes. Voir [la politique de confidentialité Streamlit](https://streamlit.io/privacy-policy).

[Signaler une anomalie](https://github.com/arthurroca66220-coder/HydroRestore/issues) avec un exemple reproductible non confidentiel. Le nom historique du dépôt est conservé pour ne pas perturber le déploiement. Les conditions de licence et de réutilisation restent à confirmer par l'auteur ; la visibilité publique du code n'est pas en elle-même une licence libre.


## V22 – Identité graphique et navigation

Logo choisi intégré dans les deux fichiers Python (aucune dépendance supplémentaire). Accueil illustré, cartes de modules, comparaison côte à côte et schémas de principe dans l’atelier. Photo de Steve Hillebrand / USFWS, domaine public, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Meandering_river_aerial_photography.jpg) ; chargement externe avec fond de couleur de repli. Aucun nouveau modèle physique.

## V22 — Parcours de restauration et carte du projet

Six étapes : territoire, état initial, restauration, simulation, évaluation, rapport. La carte lie les sections à leurs profils avant/après, compare les PK géographiques et hydrauliques et permet d’importer un axe ou un CSV de sections. Les positions proposées sont à contrôler ; le dessin direct sur carte et le reméandrage ne sont pas encore implémentés. Les modules scientifiques existants restent accessibles.
