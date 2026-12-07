# HydroRestore — V6.0

Outil exploratoire de comparaison hydraulique et hydromorphologique de scénarios de restauration fluviale. Prototype universitaire, non calibré.

## Démarrage
Python 3.12 conseillé. Dans le dossier du projet :

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sur Streamlit Community Cloud, conserver le chemin `HydroRestore_public/app.py` dans le dépôt existant et remplacer les fichiers dans ce dossier (ne pas imbriquer un nouveau dossier).

## Modules
- Accueil et navigation conditionnelle : seul le module ouvert est exécuté (sauf mode historique).
- Projet : profils synthétiques simples, irréguliers fictifs ou importés ; rugosités indépendantes par rive et lit mineur.
- Éditeur : élargissement, abaissement des banquettes, rehaussement du fond, rugosité, modification du tableau de points. Appliquer le scénario pour le conserver dans la session.
- Diagnostic : profils à axes communs, indicateurs, courbes multi-débits sur demande.
- Hydrologie : CSV ou Hub’Eau, débits classés, bilan mensuel ou annuel, fréquences calculées sur les mêmes jours modélisables. Les jours hors domaine ne sont pas assimilés à des non-débordements.
- Sédiments : D16/D50/D84 et analyse locale de sensibilité, seuils indicatifs.
- Mesures : import Q,cote, calcul des résidus, biais, RMSE, MAE ; pas de calage automatique.
- Exports : JSON (profils et paramètres seulement), CSV, PNG, diagnostic hydraulique instantané PDF et Excel. Bilan hydrologique en CSV dans son module.
- Documentation et tests ; mode historique V5.2 conservé séparément.

## Formats CSV
Profil : `x,z` (mètres), x strictement croissant ; altitudes dans un même référentiel. Limites du lit mineur à vérifier manuellement. Chronique : `date,Q`, date ISO et débit moyen journalier en m³/s. Mesures : `Q,cote`, cote observée dans le référentiel vertical du profil. Les exemples sont fictifs.

## Limites
Écoulement uniforme permanent, 1D ; pas de remous, propagation des crues, stockage, transport solide calculé ou diagnostic écologique. Exclusion optionnelle des dépressions non reliées transversalement au point bas du chenal, non équivalente à une modélisation de connectivité longitudinale. Les transitions non résolues et les débits au-delà des extrémités du levé sont rejetés. Les paramètres et les profils doivent être justifiés. La confrontation à des mesures exige des données représentatives, non fournies. Ne pas utiliser seul pour dimensionner des ouvrages ou juger du risque d’inondation. Ne pas importer de données confidentielles. Les projets sont conservés dans la session, pas durablement sur le serveur ; télécharger le JSON avant de fermer la page.

## Références
- [USACE — données de section et zones d’écoulement inefficace](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/entering-and-editing-geometric-data/cross-section-data)
- [USGS — seuils indicatifs de mobilité](https://pubs.usgs.gov/sir/2008/5093/table7.html)
- [Hub’Eau](https://hubeau.eaufrance.fr/)

## Tests
`python tests_numeriques.py` : 39 tests numériques, dont 28 historiques et 11 nouveaux. Ces tests ne remplacent ni un test complet de l’interface ni une validation terrain.
