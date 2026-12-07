# HydroRestore — V5.2

Prototype universitaire d’aide à la comparaison de scénarios hydrauliques et hydromorphologiques de restauration des cours d’eau.

## Fonctionnalités
- Sections paramétriques et profils synthétiques simples ; import de profils topographiques CSV.
- Comparaison avant/après, calcul de Manning-Strickler, débordement, indicateur de Shields, analyse de sensibilité.
- Chroniques journalières importées ou obtenues via Hub’Eau ; export des résultats.
- Guides CSV et tests numériques intégrés à l’interface.

## Utilisation locale
Python 3.12 conseillé. Dans le dossier du projet :

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Publication sur Streamlit Community Cloud
Sélectionner le dépôt GitHub, la branche `main` et le fichier `app.py`. Les dépendances sont installées automatiquement à partir de `requirements.txt`.

## Formats CSV
Topographie : `x,z` en mètres (x strictement croissant, référentiel vertical commun pour comparer les cotes).
Chronique : `date,Q`, dates ISO AAAA-MM-JJ, débit moyen journalier en m³/s. Les guides intégrés donnent des exemples. Les deux fichiers topographiques de ce dépôt sont fictifs.

## Limites scientifiques
Modèle 1D permanent et uniforme, non calibré sur le terrain. Pas de propagation de crue, de remous, de transport solide calculé ni de diagnostic écologique direct. Les valeurs de rugosité, les limites du lit mineur et le seuil de Shields sont des hypothèses à justifier. Les débits réels associés à une géométrie fictive ne représentent pas des débordements observés. Les résultats ne doivent pas servir seuls à dimensionner des travaux ou évaluer le risque d’inondation.

## Références
- [USACE — HEC-RAS, subdivision des sections](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.6/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-steady-flow-water-surface-profiles/cross-section-subdivision-for-conveyance-calculations)
- [USGS — seuils indicatifs de mobilité des sédiments](https://pubs.usgs.gov/sir/2008/5093/table7.html)
- [Hub’Eau](https://hubeau.eaufrance.fr/)

## Tests
`python tests_numeriques.py` exécute les 28 contrôles numériques intégrés. Ils vérifient les calculs, pas la validité du modèle en conditions réelles.
