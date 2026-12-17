# Plan : dépistage de la rétinopathie sur Jichi (Japon), seuil et calibration par site

**Statut : base et adaptation validées par Marc le 17 décembre 2026, avant toute lecture des stades
image par image.** Seuls les totaux par stade du fichier ont été lus. Rien n'est calculé avec les
stades avant le commit du script.

Même méthode que le [plan BRSET](brset.md), dont l'accès demande une accréditation. Jichi est en
téléchargement libre et passe donc en premier ; BRSET reste prévue comme confirmation.

## Questions

1. Le dépistage servi (`predict.py --dr-screening`) tient-il au Japon, sans rien changer ?
2. Un réglage local du seuil réduit-il les fausses alertes sans perdre la sensibilité ?
3. Un recalage local rend-il le score lisible comme une probabilité ?

## Données

[figshare](https://doi.org/10.6084/m9.figshare.4879853.v1), CC BY 4.0 (métadonnées DataCite) ;
[article](https://doi.org/10.1371/journal.pone.0179790) (Takahashi et al., 2017).

| Élément | Constat |
|---|---|
| Taille | 9 939 photos, 2 740 patients **diabétiques**, 2011-2015 |
| Centre et appareil | un seul hôpital (Jichi Medical University), un seul appareil (NIDEK AFC-230), 45°, sans dilatation |
| Étiquettes | stades de Davis modifiés : sans rétinopathie (ndr), simple (sdr), préproliférante (ppdr), proliférante (pdr) |
| Stade d'une photo | ndr 6 561, sdr 2 113, ppdr 460, pdr 805 |
| Stade lu sur quatre champs | ndr 6 129, sdr 2 260, ppdr 704, pdr 846 |
| Annotation | un seul lecteur |
| Noms des fichiers | patient, rang de la photo, œil : décision à deux yeux possible |

**Indépendance** : base absente des pré-entraînements de RETFound-Green et de RETFound, et jamais
utilisée par le projet. Les photos presque identiques (cosinus Green ≥ 0,999) à une image de RFMiD ou
d'EyePACS sont retirées avant toute mesure, et leur nombre est publié.

## Choix fixés avant calcul

- **Une photo par œil** : celle de plus petit rang. 2 644 patients ont les deux yeux, soit environ
  5 400 photos. Le champ exact (centré macula ou non) n'est pas indiqué dans les noms.
- **Positif** : sdr ou plus (« toute rétinopathie »), d'après le stade **de la photo**.
- **Formes avancées** : ppdr ou pdr. Ce n'est **pas** l'équivalent du stade ICDR ≥ 2 des autres
  bases : les chiffres « à adresser » ne se comparent donc pas d'une base à l'autre.
- **Découpage** par patient, 50/50, stratifié par stade maximal, graine 42 : « réglage » et « test ».
- **Score d'un patient** : moyenne par œil, puis maximum des deux yeux. Un patient avec un seul œil
  est gardé et compté.
- S'il y a moins de 100 patients positifs dans la moitié « test », les questions 2 et 3 sont
  descriptives.

## Mesures et critères

IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42), apparié pour les écarts.

| | Mesure | Critère |
|---|---|---|
| **1, principal** | dépistage servi inchangé, par image, seuil 0,1238, sur toute la base | sensibilité, borne basse ≥ 0,80 |
| **2** | règle C (seuil local, sensibilité visée 0,90 sur « réglage ») contre règle A (seuil servi), par patient, sur « test » | spécificité C − A, borne basse > 0 **et** sensibilité de C, borne basse ≥ 0,80 |
| **3** | recalage de Platt appris sur « réglage », par image, sur « test » | ECE (15 classes) ≤ 0,05 **et** borne haute de l'écart après − avant < 0 |

La règle B (seuil patient servi, 0,178) est publiée à côté. Pour les trois règles, le rapport donne
les fausses alertes **et les cas ratés pour 100 examens** : si les alertes baissent parce que plus
de malades sont ratés, cela doit se voir.

Secondaires, sans verdict :

- réponse en trois niveaux, avec la part à revoir par un humain ;
- adresser seulement les formes avancées ;
- nombre de patients annotés nécessaires (50, 100, 200, 400) ;
- mesure 1 refaite avec le stade lu sur quatre champs. Une photo jugée saine peut venir d'un œil
  malade dans un autre champ : cet écart dit ce que rate une photo unique.

## Ce que ce plan ne montrera pas

- Un seul hôpital, un seul appareil, un seul lecteur : une partie des « erreurs » peut venir de lui.
- Ce sont des patients suivis à l'hôpital, pas un dépistage en ville.
- Ni âge, ni sexe, ni qualité d'image : aucune analyse par sous-groupe.
- Un seuil ou un recalage appris sur Jichi ne vaut que pour Jichi.

## Conséquences prévues

| Résultat | Suite |
|---|---|
| 1 atteint | une base externe de plus ; seuil servi inchangé |
| 1 non atteint | limite écrite dans le README, la fiche du modèle et la note J90 |
| 2 atteint | règle C ajoutée à la [procédure d'adaptation](../ADAPTATION_SITE.md) ; aucun seuil japonais servi par défaut |
| 2 non atteint | le réglage local ne suffit pas : les fausses alertes viennent alors surtout du classement |
| 3 atteint ou non | ligne ajoutée au bilan par base ; pas de score présenté comme une probabilité sans recalage local |

Les résultats sont publiés dans tous les cas. Après lecture, aucun autre réglage sur Jichi, hors la
[comparaison à un modèle classique](valeur_ajoutee.md), écrite avant elle aussi.

## Exécution

1. Représentations calculées sans lire les stades : `python scripts/jichi.py --embeddings-only`.
2. Plan, script et tests commités et poussés.
3. Passage unique : `python scripts/jichi.py --plan-valide 2026-12-17`. Le rapport
   `results/jichi.json` ne contient que des totaux et n'est jamais réécrit.

## Résultat (17 décembre 2026, passage unique)

Rapport : [`results/jichi.json`](../../results/jichi.json), commit du script `3e8fde4`. 5 384 photos,
2 740 patients, dont 997 avec rétinopathie ; aucun doublon avec RFMiD ni EyePACS.

| Question | Résultat | Critère |
|---|---|---|
| **1. Dépistage servi, par image** | sensibilité **0,758 [0,735 ; 0,780]**, spécificité 0,666 [0,648 ; 0,683] | borne basse ≥ 0,80 : **non atteint** |
| **2. Moins de fausses alertes par un seuil local** | spécificité C − A **−0,155 [−0,181 ; −0,132]** ; sensibilité de C 0,904 [0,877 ; 0,930] | borne basse de l'écart > 0 : **non atteint** |
| **3. Calibration après recalage** | ECE 0,103 → **0,032**, écart −0,071 [−0,083 ; −0,041] | ≤ 0,05 et baisse démontrée : **atteint** |

AUROC par image : 0,797 [0,781 ; 0,813] pour toute rétinopathie, 0,912 [0,897 ; 0,925] pour les formes
avancées.

Pour 100 examens (1 370 patients de la moitié « test », deux yeux, 36 % de malades) :

| Règle | Sensibilité | Spécificité | Adressés | Fausses alertes | Malades ratés | dont formes avancées |
|---|---|---|---|---|---|---|
| A, seuil image servi | 0,827 | 0,550 | 58,7 | 28,6 | 6,3 | 0,2 |
| B, seuil patient servi | 0,737 | 0,694 | 46,3 | 19,5 | 9,6 | 0,7 |
| C, seuil local | 0,904 | 0,396 | 71,3 | 38,5 | 3,5 | 0,1 |

**Lecture.**

- Le seuil servi rate surtout des formes simples : il repère 94 % des photos de formes avancées, mais
  environ 63 % des formes simples (calculé à partir des totaux du rapport).
- Le seuil local fait ce qu'on lui demande : il rend la sensibilité visée. Mais ici le seuil servi
  était déjà trop haut, donc le recaler **ajoute** des fausses alertes. Régler le seuil ne peut pas
  améliorer les deux à la fois : il faudrait un meilleur classement.
- Le recalage des probabilités fonctionne sur ce site. La médiane des tirages passe sous 0,05 dès
  50 patients, mais il en faut 200 pour que 91 % des tirages y soient.

Secondaires, sans verdict :

- **Trois niveaux** : 10 % des patients sains adressés directement et 5,6 % des malades classés « pas
  de signe », mais **57 % des patients à revoir par un humain**.
- **Adresser seulement les formes avancées** : 7,6 fausses alertes pour 100 examens et 90 % des formes
  avancées repérées, mais 67 % des formes simples non adressées. Ce choix serait médical.
- **Stade lu sur quatre champs** : sensibilité 0,729 [0,705 ; 0,751]. Une photo unique rate une partie
  de la maladie.

**Conséquences, comme prévu.** Seuil servi inchangé, aucun autre réglage sur Jichi. Limite ajoutée au
README, à la fiche du modèle, à la note J90 et à la fiche partenaires.
