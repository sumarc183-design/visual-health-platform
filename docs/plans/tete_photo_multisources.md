# Plan : tête « photo » apprise sur plusieurs sources

**Statut : proposé le 1er décembre 2026 ; le tuteur a donné son accord le 1er décembre 2026
pour le rédiger et le lancer sans nouvelle validation. Écrit et commité avant tout calcul
d'analyse** (seules les représentations des images sont calculées avant, sans lire les
étiquettes).

## Pourquoi

La [tête photo](tete_photo.md) apprise sur un seul centre (PAD-UFES-20, Brésil) classe bien
dans ce centre (0,885) mais se transpose mal ailleurs (DDI 0,641). Hypothèse : avec un seul
centre, la tête apprend des particularités du centre (appareil, lumière, cadrage, population)
plutôt que la lésion. La tête de dermoscopie, apprise sur trois sources (ISIC 2019), tient
au contraire sur une base externe (DERM12345, 0,947). Question : une tête apprise sur
**plusieurs** sources de photos se transpose-t-elle à une source jamais vue ?

## Données (toutes sur le poste, aucune demande d'accès)

| Source | Photos | Origine | Étiquette « malin » | Groupe pour le découpage |
|---|---|---|---|---|
| PAD-UFES-20 | 2 298, smartphone | Brésil | BCC, SCC, MEL ; ACK, NEV, SEK bénins | patient |
| MILK10k, photos cliniques en gros plan | 5 240 (dont 123 « indéterminées », retirées) | consortium MILK | `diagnosis_1` = Malignant ; Benign = bénin | lésion (`lesion_id`) |
| DDI | 656, photos cliniques | États-Unis | `malignant` | image (pas d'identifiant patient) |

Les photos cliniques de MILK10k n'ont jamais été utilisées dans le projet (seules ses images
de dermoscopie l'ont été). Leurs représentations PanDerm-Large sont calculées une fois
(environ 55 minutes) et mises en cache.

## Méthode (fixée avant calcul)

1. **Tâche unique, binaire** : malin contre bénin, avec les correspondances du tableau.
2. **Validation en laissant une source de côté** : trois tours ; à chaque tour, apprentissage
   sur deux sources, test sur la troisième, jamais vue.
3. Dans chaque tour, les deux sources d'apprentissage sont découpées par groupe : 85 %
   apprentissage, 15 % validation (`GroupShuffleSplit`, graine 0). Quasi-doublons (cosinus
   ≥ 0,999) fusionnés dans les groupes avant tout découpage, toutes sources confondues ;
   une image de test liée à une image d'apprentissage est retirée du test.
4. **Tête** : sonde linéaire standard du projet (`fit_head`, une sortie, 30 epochs, graine
   42), sans rééquilibrage des sources ni réglage. Une seule variante.
5. **Seuil** : choisi sur la validation du tour pour une sensibilité de 0,90, puis figé.
6. **Mesures sur la source laissée de côté** : AUROC, sensibilité et spécificité au seuil
   figé ; IC à 95 % par bootstrap sur les groupes (1 000 tirages, graine 42). Sur DDI,
   AUROC par phototype et comparaison appariée avec la tête photo mono-source (0,641) et la
   tête P (0,583), descriptives.

## Critère (fixé avant calcul)

La tête multi-sources est jugée **transférable à une source jamais vue** si, **pour chacune
des trois sources laissées de côté**, l'AUROC atteint au moins 0,70 et la borne basse de son
IC à 95 % dépasse 0,60.

## Biais et limites déclarés à l'avance

- DDI a déjà servi deux fois (tête P, tête photo) : ses résultats sont connus. PAD-UFES-20
  aussi.
- MILK10k ne figure pas par son nom parmi les sources de pré-entraînement de PanDerm (article,
  version 3) ; un recouvrement avec ses sources privées australiennes (MMT, NSSI) ne peut pas
  être exclu. Les auteurs de PanDerm ont évalué leur modèle sur PAD-UFES-20 et DDI.
- Les définitions de « malin » diffèrent : kératose actinique bénigne dans PAD-UFES-20,
  « indéterminée » (retirée) dans MILK10k ; DDI compte des malignités absentes des deux
  autres (lymphomes cutanés).
- MILK10k pèse plus que les deux autres et compte surtout des lésions malignes (environ
  70 %) : sans rééquilibrage, la tête peut s'y adapter davantage.
- Les groupes ne sont pas des patients partout (lésion pour MILK10k, image pour DDI) : les
  IC peuvent être un peu trop étroits.

## Conséquences prévues

- **Critère atteint** : rien n'est servi tout de suite ; une option « photo » de `predict.py`
  demanderait un second plan (tête apprise sur les trois sources, seuil vérifié sur une
  quatrième source ou chez un partenaire). Têtes gardées en local.
- **Critère non atteint** : l'usage reste limité à la dermoscopie ; la limite d'usage cite
  le résultat.
- Aucune image ni étiquette n'est versionnée ; seuls des totaux sont publiés.

## Coût

Représentations : environ 55 minutes (5 240 images à environ 0,6 s). Analyse : moins d'une
minute.
