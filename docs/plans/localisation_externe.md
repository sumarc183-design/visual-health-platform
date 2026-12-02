# Plan : validation externe de la localisation des lésions

**Statut : proposé le 1er décembre 2026 ; validé par le tuteur le 1er décembre 2026, avant
tout téléchargement et tout calcul, avec une consigne : utiliser une base qui ne demande
aucune demande d'accès. La base principale devient donc DDR (voir « Choix de la base »).** Plan J60 (validation externe de la localisation, relevée par l'audit du
1er décembre).

## Pourquoi

La segmentation des lésions (cartes de `predict.py --explain`) n'est mesurée que sur
IDRiD : 54 images d'apprentissage, 27 de test, un seul centre indien, toutes malades. Sur le
test, Green dépasse nettement la position seule pour les exsudats durs (AP 0,651 contre
0,140) et le disque optique (0,919 contre 0,219), beaucoup moins pour les hémorragies (0,309)
et les microanévrismes (0,083). Question : la segmentation apprise sur IDRiD, **appliquée
sans réapprentissage**, dépasse-t-elle encore la position seule sur un autre centre ?

## Bases candidates (pages officielles lues le 1er décembre)

| Base | Masques | Origine | Accès et licence | Point d'attention |
|---|---|---|---|---|
| e-ophtha (ADCIS, OPHDIAT) | EX : 47 images avec exsudats + 35 sans lésion ; MA : 148 images avec microanévrismes ou petites hémorragies + 233 sans | France, réseau de télémédecine | formulaire, lien valable 7 jours ; recherche non commerciale, aucune redistribution | pas d'exsudats mous ; regroupement par visite de patient fourni |
| FGADR (IIAI) | 1 842 images : MA, HE, EX, SE, IRMA, NV | surtout Émirats arabes unis | accord signé envoyé par e-mail aux auteurs ; recherche non commerciale, aucune redistribution | délai de réponse inconnu |
| **DDR** (Nankai) | EX, HE, MA, SE (effectifs à relever dans l'article) | Chine | téléchargement direct ; CC BY-NC-SA 4.0 | **fait partie du pré-entraînement de Green** (constat du 13 nov.) : mesure non aveugle pour Green |

**Choix de la base (consigne du tuteur du 1er décembre)** : e-ophtha et FGADR demandent un
formulaire ou un accord signé ; seule **DDR** se télécharge directement (CC BY-NC-SA 4.0).
DDR devient la base principale. Elle compte 757 images avec masques de lésions d'après
l'article (EX, HE, MA, SE ; effectifs vérifiés au téléchargement, avant tout calcul). Elle
fait partie du pré-entraînement de Green (images sans masques, apprentissage
auto-supervisé) : la mesure n'est pas aveugle pour Green, et la comparaison avec RETFound
sert de contrôle. e-ophtha et FGADR restent des pistes si le projet demande ces accès plus
tard.

## Méthode (fixée avant calcul)

1. **Modèles et têtes inchangés** : les régressions logistiques par case apprises sur les
   54 images d'apprentissage d'IDRiD (Green, grille native ; RETFound en comparaison),
   appliquées telles quelles. Aucun réapprentissage, aucun réglage.
2. **Prétraitement identique à IDRiD** (même redimensionnement, même masque de rétine, même
   grille de 56×56 ; une case est positive dès un pixel de lésion, comme sur IDRiD).
3. **Mesure** : précision moyenne (AP) par type de lésion présent dans la base, sur la
   rétine, comparée à la **référence de position** (fréquence de la lésion à chaque position
   dans l'apprentissage IDRiD, qui ne regarde pas l'image).
4. Quasi-doublons fusionnés avant le bootstrap (cosinus ≥ 0,999), y compris avec IDRiD : une
   image de DDI presque identique à une image d'apprentissage d'IDRiD est retirée.
5. IC à 95 % par bootstrap (1 000 tirages, graine 42), écarts appariés. DDR ne fournit pas
   d'identifiant patient : regroupement par image et quasi-doublon, comme pour DDI.

## Critères (fixés avant calcul)

- **Principal** (DDR, exsudats durs, Green) : la localisation est jugée **transférable** si
  la borne basse de l'IC de l'écart AP Green − position dépasse 0,10.
- **Secondaires, descriptifs** : hémorragies, exsudats mous et microanévrismes (AP faible
  attendue pour ces derniers, comme sur IDRiD) ; même écart pour RETFound, dont le
  pré-entraînement ne contient pas DDR ; Green − RETFound.

## Biais et limites déclarés à l'avance

- DDR fait partie du pré-entraînement de Green : un bon résultat de Green pourrait en partie
  venir de là ; RETFound sert de contrôle.
- Les masques ne suivent pas exactement la même convention qu'IDRiD (contour, lésions
  minuscules) ; ce décalage joue contre le transfert et n'est pas corrigé.
- Le pré-entraînement de RETFound (MEH-MIDAS et Kaggle EyePACS seulement, vérifié pour le
  [plan glaucome](glaucome.md)) ne contient pas DDR : RETFound est aveugle à DDR.
- Mesure par case de 56×56, pas au pixel : elle juge la zone, pas le contour.

## Conséquences prévues

- **Critère atteint** : la limite du README devient « validée sur un second centre pour les
  exsudats durs », avec les chiffres ; rien ne change dans `predict.py`.
- **Critère non atteint** : les cartes de `--explain` restent présentées comme une aide
  visuelle non validée hors d'IDRiD.
- Aucune image ni aucun masque n'est versionné (licences) ; seuls des totaux sont publiés.

## Prérequis

- Validation du plan par le tuteur (faite le 1er décembre, base sans demande d'accès).
- Téléchargement direct de DDR (Google Drive des auteurs), archives supprimées après
  extraction ; seule la partie « segmentation des lésions » est gardée.
- Script écrit et commité avant le calcul ; passage unique.
- Calcul : quelques minutes (représentations de quelques centaines d'images, environ 0,5 s
  par image).

## Résultat (passage unique du 2 décembre 2026)

Calculé une seule fois le 2 décembre après-midi, script commité avant le calcul
(`62c3011` ; lancé depuis `21f47ee`, qui n'ajoute qu'un plan sans rapport). Rapport :
[`results/localisation_externe.json`](../../results/localisation_externe.json), avec les
empreintes des entrées. Masques d'IDRiD retéléchargés le 2 décembre avec le compte déjà
utilisé : inventaire identique à celui du 6 novembre (486 fichiers).

- **757 images DDR**, toutes gardées : aucune image liée à IDRiD (cosinus ≥ 0,999), aucune
  paire de quasi-doublons dans DDR.
- Précision moyenne (AP) par case, 56×56, sur la rétine ; IC à 95 % par bootstrap
  (1 000 tirages, graine 42) :

| DDR (757 images) | Images avec la lésion | Position seule | RETFound | Green | Green − position | RETFound − position | Green − RETFound |
|---|---|---|---|---|---|---|---|
| **Exsudats durs** | 485 | 0,027 | 0,162 | **0,447** | **+0,421 [+0,396 ; +0,444]** | +0,136 [+0,109 ; +0,166] | +0,285 [+0,254 ; +0,315] |
| Hémorragies | 601 | 0,024 | 0,055 | 0,269 | +0,245 [+0,219 ; +0,273] | +0,031 [+0,020 ; +0,045] | +0,214 [+0,189 ; +0,239] |
| Exsudats mous | 238 | 0,004 | 0,062 | 0,057 | +0,053 [+0,038 ; +0,078] | +0,058 [+0,040 ; +0,077] | −0,005 [−0,029 ; +0,026] |
| Microanévrismes | 570 | 0,009 | 0,010 | 0,057 | +0,049 [+0,037 ; +0,064] | +0,001 [+0,000 ; +0,003] | +0,048 [+0,036 ; +0,062] |

- **Critère principal atteint** : pour les exsudats durs, la borne basse de l'écart
  Green − position (+0,396) dépasse 0,10. La segmentation apprise sur IDRiD, appliquée sans
  réapprentissage, reste nettement au-dessus de la position seule sur un second centre.
- **Le niveau baisse** par rapport au test IDRiD (exsudats durs, Green : 0,651 → 0,447). La
  position seule baisse aussi (0,140 → 0,027) : DDR contient des images sans la lésion (272 sur 757
  pour les exsudats durs) et des masques d'une autre convention ; les AP des deux bases ne se comparent pas directement.
- **Contrôle du pré-entraînement** : DDR fait partie du pré-entraînement de Green, pas de
  RETFound. RETFound, aveugle à DDR, dépasse aussi la position pour les exsudats durs
  (+0,136 [+0,109 ; +0,166]) : le transfert ne s'explique pas seulement par le
  pré-entraînement. L'écart Green − RETFound (+0,285) peut en revanche en venir en partie, et
  aussi de la grille plus fine de Green ; ces causes restent confondues.
- Secondaires : hémorragies nettement au-dessus de la position avec Green ; exsudats mous et
  microanévrismes faibles (AP ≈ 0,06), comme attendu.

**Limites ajoutées après calcul.**
- Les tokens d'IDRiD (archivés, calculés le 6 novembre sur GPU avec une autre version de
  torch) et ceux de DDR (calculés le 2 décembre sur CPU, torch 2.15) ne viennent pas du même
  poste : de petites différences numériques sont possibles ; non mesurées.
- **Portée** : le « Pourquoi » de ce plan rattache la segmentation aux cartes de
  `predict.py --explain`. C'est inexact : `--explain` produit des **cartes d'occlusion** de la
  tête de classification ; la segmentation par case mesurée ici reste un script séparé
  (« pas de segmentation dans `predict.py` », README). Ce résultat valide donc la
  segmentation sur tokens, **pas** les cartes d'occlusion de `--explain`, qui restent sans
  validation externe. La conséquence prévue (« la limite du README devient validée sur un
  second centre ») s'applique à la segmentation seulement.
