# Plan : performances par sous-groupe (âge, sexe, teint de peau)

**Statut : proposé et validé par le tuteur le 26 novembre 2026, avant tout calcul.**

Aucun chiffre par sous-groupe n'a été calculé à ce jour. Les découpages, les mesures et la règle
de lecture ci-dessous sont fixés avant le calcul et ne seront pas retouchés après lecture.

## Pourquoi

Les résultats actuels sont des moyennes sur des bases entières. Un modèle peut être bon en
moyenne et nettement moins bon chez les patients jeunes, chez les femmes ou sur peau foncée.
Ce plan mesure ces écarts sur les modèles **déjà servis ou déjà retenus**, sans en apprendre de
nouveaux.

## Ce que les bases permettent

| Base | Âge | Sexe | Teint de peau | Utilisée ici |
|---|---|---|---|---|
| ISIC 2019, test (peau) | oui (approx.) | oui | non | oui |
| MILK10k, dermoscopie (peau) | oui (approx.) | oui | `skin_tone_class` 0 à 5 | oui |
| ODIR-5K, test (rétine) | oui | oui | – | oui |
| EyePACS, Messidor-2, DeepDRiD, DDR, IDRiD (rétinopathie) | non | non | – | non : rien à découper |
| Fitzpatrick17k, SCIN, PAD-UFES-20 | – | – | phototype | non : photos cliniques ou de smartphone, hors de l'usage servi (dermoscopie) |

Le dépistage de la rétinopathie ne peut donc **pas** être découpé par âge ou par sexe avec les
bases disponibles. Le plan le dit tel quel.

## 1. Peau : tête servie P (PanDerm, ISIC 2019)

Scores déjà archivés de la tête servie, sans nouveau calcul de modèle.

- **ISIC 2019, test officiel** (6 191 images sans « UNK ») :
  - sexe : homme, femme ;
  - âge : ≤ 40 ans, 41 à 60 ans, > 60 ans.
  - Les valeurs manquantes forment un groupe à part, rapporté sans critère.
- **MILK10k, images dermoscopiques** (5 240 lésions, base externe) :
  - teint de peau, en trois groupes fixés d'avance : classes 0 à 2, classe 3, classes 4 et 5 ;
  - sexe et âge, avec les mêmes groupes que pour ISIC.
  - Le sens de l'échelle `skin_tone_class` (de la peau claire à la peau foncée, ou l'inverse)
    est **à vérifier dans la documentation MILK10k avant le calcul**. Les effectifs par
    classe, eux, sont déjà connus : 0 : 12, 1 : 210, 2 : 1 012, 3 : 6 348, 4 : 2 132,
    5 : 766 images (cliniques et dermoscopiques).

**Mesures** : AUROC du mélanome (mesure principale, comme pour les validations J90) et AUROC
macro, dans chaque groupe.

## 2. Rétine : tête de la baseline ODIR (RETFound, 8 classes)

- **ODIR-5K, test par patient** (965 images) :
  - sexe ;
  - âge : ≤ 50 ans, 51 à 65 ans, > 65 ans.
- **Tête** : la même tête que la baseline (`head_scores`, graine 42). Elle redonne l'AUROC macro
  publiée, 0,848.

**Mesure** : AUROC macro.

## Règle de lecture (fixée)

Pour chaque groupe, on mesure l'écart « groupe − reste de la base ». L'IC à 95 % est obtenu par
bootstrap apparié : 1 000 tirages, graine 42, par lésion sur MILK10k, par patient sur ODIR,
par image sur ISIC 2019 (le test n'a pas d'identifiant de lésion).

- **Écart signalé** : l'IC exclut 0 **et** l'écart dépasse 0,03 en valeur absolue.
- **Effectif insuffisant** : moins de 30 cas positifs pour la mesure dans le groupe. Le groupe
  est rapporté, mais sans conclusion.
- Le nombre de comparaisons est élevé (une trentaine). Un écart isolé, juste au-dessus du seuil,
  se lit comme une piste à confirmer, pas comme une preuve.

## Précisions fixées avant le calcul (26 novembre 2026)

Elles ont été écrites après la validation et avant tout calcul, sans aucun chiffre par groupe
sous les yeux.

- **Échelle de teint** : d'après la page MILK10k Benchmark de l'ISIC, `skin_tone_class` va de
  0 (très foncé) à 5 (très clair). Le groupe 0 à 2 réunit donc les peaux les plus foncées.
- **Bootstrap** : à chaque tirage, on rééchantillonne les grappes de toute la base (image,
  lésion ou patient), puis on mesure le groupe et le reste dans ce même tirage. Les tirages
  où une mesure n'est pas définie sont écartés et comptés.
- **AUROC macro** : on ne garde que les classes ayant au moins 30 positifs dans le groupe et
  au moins un dans le reste. La liste des classes gardées est rapportée. Si aucune classe ne
  convient, la mesure est notée « effectif insuffisant ».
- **Mélanome** : « effectif insuffisant » s'il y a moins de 30 mélanomes dans le groupe.

## Conséquence prévue

Les écarts signalés et les groupes à effectif insuffisant sont écrits dans le README, dans
`docs/DERMATOLOGIE.md` (peau) et dans la note J90, avec la limite d'usage qui en découle
(par exemple « non évalué sur peau foncée » si l'effectif manque). **Ce plan ne modifie aucun
modèle servi.** Une correction éventuelle (seuil par groupe, nouvelle tête) demanderait son
propre plan.

## Réserves

- Les tests ISIC 2019 et ODIR ont déjà été lus pour les modèles actuels. Le découpage par
  groupe n'a jamais été regardé.
- L'âge ISIC et MILK10k est arrondi à 5 ans près. Les groupes sont donc approximatifs aux
  frontières.
- `skin_tone_class` est une estimation fournie avec MILK10k, pas un phototype de Fitzpatrick
  évalué par un dermatologue.
- Les photos les plus foncées (classes 0 et 1) sont rares. Le premier groupe risque d'être
  dominé par la classe 2.

## Exécution prévue (après validation)

Un script sur CPU, `scripts/subgroup_performance.py`, qui lit les scores archivés et les
métadonnées. Il écrit `results/subgroup_performance.json` (totaux par groupe seulement, rien
par image) et s'accompagne d'un test sur données synthétiques.

## Résultat (passage unique du 26 novembre 2026)

Calculé une seule fois, avec les règles et précisions ci-dessus. Fichier :
`results/subgroup_performance.json` (totaux par groupe). L'ensemble des bases redonne bien les
chiffres publiés : ISIC 2019 macro 0,918 ; ODIR 0,848.

### Peau, tête servie P : deux écarts nets, confirmés sur une base externe

| Groupe | Base | Mélanomes | AUROC mélanome, groupe / reste | Écart [IC 95 %] |
|---|---|---|---|---|
| **≤ 40 ans** | ISIC 2019 test | 227 | 0,872 / 0,916 | **−0,043 [−0,070 ; −0,017]** |
| **≤ 40 ans** | MILK10k | 52 | 0,764 / 0,900 | **−0,136 [−0,221 ; −0,062]** |
| **Teint 0-2 (plus foncé)** | MILK10k | 137 | 0,793 / 0,897 | **−0,103 [−0,149 ; −0,058]** |

- **Patients de 40 ans ou moins** : le mélanome est moins bien classé sur les deux bases.
  L'AUROC macro est aussi plus basse (ISIC −0,039 ; MILK10k −0,037), donc ce n'est pas propre
  au mélanome.
- **Peau plus foncée** (teint 0 à 2 de MILK10k, 617 lésions) : nette baisse pour le mélanome.
  À l'inverse, l'AUROC macro y est plus haute (+0,078, classes MEL, NV, BCC, AK, BKL). Les
  teints 0 et 1 sont rares (environ 110 lésions) : le groupe est surtout fait du teint 2.
  **La peau très foncée n'est donc pas évaluée.**
- **Plus de 60 ans** : le mélanome est mieux classé (ISIC +0,024, sous le seuil de 0,03 ;
  MILK10k +0,046, signalé).
- **Sexe** : un écart est signalé sur les deux bases, mais **en sens opposé** (femmes moins
  bien classées sur ISIC, −0,031 ; hommes sur MILK10k, −0,035, borne à −0,000). Ce n'est pas un
  écart cohérent : c'est une piste, pas une conclusion.
- Le teint 3 est signalé (mélanome +0,053, macro −0,055), mais c'est surtout l'image en miroir
  du groupe 0-2, puisque le teint 3 représente 60 % de la base.

### Rétine, tête de la baseline ODIR

- Aucun écart net selon le sexe ni l'âge. Seul le groupe des 50 ans ou moins sort tout juste
  du seuil : +0,063 [+0,000 ; +0,120], sur deux classes seulement (N, D). C'est une piste.
- Le dépistage de la rétinopathie n'a pas pu être découpé (aucune base n'a l'âge ni le sexe).
- L'empreinte du checkpoint RETFound n'est pas vérifiable sur ce poste (avertissement
  habituel).

### Conséquence, comme prévu

Aucun modèle servi n'est modifié. La limite d'usage de la tête peau est écrite dans le README,
dans `docs/DERMATOLOGIE.md` et dans la note J90 : **moins fiable pour le mélanome chez les
patients de 40 ans ou moins et sur peau plus foncée ; non évaluée sur peau très foncée.**

Réserve : une trentaine de comparaisons. Les deux écarts retenus tiennent parce qu'ils sont
grands et qu'ils vont dans le même sens d'une base à l'autre (âge) ou qu'ils sont mesurés sur
une base externe avec un IC loin de 0 (teint), pas parce qu'ils passent le seuil une fois.
