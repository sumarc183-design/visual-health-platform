# Repères face aux systèmes commerciaux, sur leur critère (exploratoire)

*Plan court du 18 décembre 2026, commité avec son script avant tout calcul. **Exploratoire** :
toutes les bases ont déjà été lues ; rien n'est réglé, les seuils servis restent ceux de l'outil.
Version corrigée avant calcul d'après l'audit du 18 décembre (unité des chiffres d'EyeArt, sens de
variation de la spécificité, traçabilité des scores).*

## Question

Les systèmes commerciaux de dépistage de la rétinopathie diabétique publient leurs résultats pour
la rétinopathie **à adresser** (plus que légère), par patient ou par œil. Nos résultats publiés
portent surtout sur **toute rétinopathie, par image**. Sur ce même critère et dans la même unité,
où se situe le dépistage servi (`--dr-screening`) ?

## Repères bibliographiques (autres populations, autres références)

Ces chiffres ne forment pas un classement : populations, référence, appareils, protocole et
traitement des images non évaluables diffèrent, et les études sont menées ou financées par les
fabricants.

| Système | Étude | Unité | Critère | Sensibilité | Spécificité |
|---|---|---|---|---|---|
| IDx-DR (LumineticsCore) | Abràmoff et al., *npj Digit Med* 2018 ; 900 patients inclus, 10 centres de soins primaires (États-Unis), référence : centre de lecture, photos dilatées | patient | plus que légère (ETDRS ≥ 35, ou œdème maculaire) | 87,2 % | 90,7 % |
| EyeArt | Ipp et al., *JAMA Netw Open* 2021, tableau 2 ; 893 patients, 15 centres (États-Unis), sans dilatation | **œil** | plus que légère | 95,5 % (273/286) | 85,0 % (1 054/1 240) ; 87,7 % après correction de l'enrichissement |
| Medios (hors ligne, smartphone) | Natarajan et al., *JAMA Ophthalmol* 2019 ; 213 patients évaluables (Mumbai), référence : ophtalmologiste | patient | rétinopathie à adresser | 100 % (IC 78 à 100 %) | 88,4 % |

## Mesures

Pour chaque base, au seuil servi, sans aucun réglage :

- « à adresser » = stade ≥ 2 de la base (rétinopathie modérée ou plus ; pour Jichi, stade de
  Davis ≥ 2, comme dans `results/jichi.json`) ;
- **par patient**, deux règles servies : **A**, adressé si une image dépasse le seuil par image ;
  **B** (`--patient-eyes`), moyenne des images de chaque œil, maximum des deux yeux, seuil par
  patient. B demande l'œil : Messidor-2, DeepDRiD, Jichi seulement ;
- **par œil** (repère d'EyeArt), règle A : œil adressé si une de ses images dépasse le seuil par
  image ; Messidor-2, DeepDRiD, Jichi ;
- sensibilité sur les patients (ou yeux) à adresser ; spécificité sur ceux sans rétinopathie à
  adresser (stades 0 et 1) et, à côté, spécificité sur ceux sans aucune rétinopathie (stade 0),
  **avec leurs dénominateurs**. L'écart entre les deux dépend de la part d'alertes chez les stades 1 ;
- adressés pour 100 examens ; IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42).

Bases : Messidor-2 (874 examens), DeepDRiD (500 patients), FDR26 (1 918 patients, sans l'œil),
Jichi (2 740 patients, base entière, mêmes photos retenues que le 17 décembre).

**Traçabilité, contrôlée avant toute mesure.** Les scores de Messidor-2, DeepDRiD et FDR26 viennent
des archives locales `results/confirmation_*.npz` : leur empreinte est enregistrée, et leurs
sensibilité et spécificité par image au seuil servi doivent redonner exactement celles de
`results/doublons_confirmations_retine.json`, dont le seuil doit être celui de la tête chargée.
Sinon, rien n'est mesuré. Les scores de Jichi sont recalculés avec la tête servie.

## Ce que cette analyse ne montrera pas

- **Pas une comparaison directe** ni un classement : ce sont des repères.
- Pas de critère de succès, pas de verdict : le résultat situe l'outil, il ne le valide pas.
- Aucun réglage ne suivra cette lecture sur ces quatre bases.

## Exécution

`python scripts/comparaison_existant.py` écrit `results/comparaison_existant.json`, une seule
fois. Calcul de quelques minutes sur le PC.

## Résultat (passage unique du 18 décembre 2026, exploratoire)

Calcul sur `ec9f720`, juste après le commit du plan ; les trois archives redonnent exactement les
chiffres par image publiés ([résultat](../../results/comparaison_existant.json)). IC à 95 % par
patient.

| Base | Unité, règle | À adresser / sans | Sensibilité (à adresser) | Spécificité (sans rétinopathie à adresser) | Spécificité (sans rétinopathie) | Adressés pour 100 |
|---|---|---|---|---|---|---|
| Messidor-2 | patient, B | 268 / 606 | 0,937 [0,905 ; 0,964] | 0,432 [0,390 ; 0,468] | 0,443 | 68,1 |
| Messidor-2 | œil, A | 457 / 1 287 | 0,937 [0,912 ; 0,959] | 0,395 [0,364 ; 0,426] | 0,409 | — |
| DeepDRiD | patient, B | 248 / 252 | 0,980 [0,960 ; 0,996] | 0,464 [0,402 ; 0,526] | 0,577 | 75,6 |
| DeepDRiD | œil, A | 432 / 568 | 0,993 [0,983 ; 1,000] | 0,275 [0,230 ; 0,317] | 0,320 | — |
| FDR26 | patient, A | 1 227 / 691 | 0,786 [0,762 ; 0,807] | 0,700 [0,666 ; 0,734] | 0,735 | 61,1 |
| Jichi | patient, B | 390 / 2 350 | 0,962 [0,941 ; 0,979] | 0,617 [0,598 ; 0,636] | 0,694 | 46,5 |
| Jichi | œil, A | 676 / 4 708 | 0,941 [0,921 ; 0,958] | 0,602 [0,585 ; 0,617] | 0,666 | — |

Règle A par patient (une image suffit) : sensibilité 0,970 à 1,000, mais spécificité 0,175 à 0,466
sur Messidor-2, DeepDRiD et Jichi ; détail dans le JSON.

**Lecture.** Sur le critère des systèmes commerciaux, la **sensibilité** du dépistage servi est du
même ordre que les repères publiés (0,94 à 0,98 par patient avec la règle B), sauf au Maroc (0,79).
La **spécificité** en est loin : 0,43 à 0,62 par patient, contre 0,85 à 0,91 pour IDx-DR, EyeArt et
Medios dans leurs études. Le seuil servi a été choisi pour repérer **toute** rétinopathie ; il adresse
donc beaucoup de patients qui n'ont qu'une forme légère ou rien. Ce ne sont pas des comparaisons
directes, mais l'écart est assez grand pour conclure : **à ce seuil, l'outil n'apporte pas de valeur
ajoutée en précision face à ces systèmes**. Un apport éventuel est à chercher ailleurs (seuil
adapté au site, coût, socle commun à plusieurs maladies), et viser la rétinopathie à adresser
demanderait une décision médicale et un nouveau plan, sur une base non lue.
