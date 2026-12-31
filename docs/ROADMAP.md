# Roadmap Visual Health

État au 29 décembre 2026. Une ligne par objectif : le résultat, sa limite et le lien vers le détail.

| Jalon | Échéance | État |
| --- | --- | --- |
| J30 — Socle | 1er décembre 2026 | Atteint |
| J60 — Localisation | 31 décembre 2026 | Validé le 11 décembre, avec une réserve sur la calibration |
| J90 — Modularité démontrée | 30 janvier 2027 | En cours : glaucome retenu le 11 décembre et confirmé le 29, aucune donnée partenaire obtenue |

## J30 — Socle (1er décembre 2026)

- [x] **Modèle de référence** (3-4 nov.) : RETFound figé et tête linéaire, AUROC macro sur le test de
  0,846 sur RFMiD et 0,848 sur ODIR. Le balayage de 24 réglages de la tête n'a pas montré de gain.
  [Résultats](RESULTATS.md#résultats)
- [x] **Protocole d'évaluation** (3 nov.) : intervalles à 95 %, comparaisons appariées, test mis de côté.
  [Guide](guide/entrainement.md)
- [x] **Prétraitement commun** (4 nov.) : +0,020 d'AUROC sur ODIR, neutre sur RFMiD ; réduit un raccourci
  lié à l'appareil photo. [Guide](guide/entrainement.md#prétraitement-commun-crop-mask)
- [x] **Contrôle qualité** : flou et résolution toujours actifs ; avertissement « visibilité réduite » en
  option (`--quality-warning`). Sur DDR, il repère 67 % des images non gradables, avec 17 % de fausses
  alertes : il avertit, il ne rejette jamais. Non validé pour les défauts légers.
  [Détail](QUALITE_EXPOSITION.md)
- [x] **Type d'image** (9 nov.) : 499 fonds d'œil sur 500 et 499 dermoscopies sur 500 bien reconnus.
  Critère « aucune erreur croisée » **non atteint** : avertissement, jamais de blocage. Le routeur ne
  distingue pas une photo de peau ordinaire d'une dermoscopie, qui doit donc être déclarée.
  [Détail](MODALITE.md)

## J60 — Localisation (31 décembre 2026)

Validé le 11 décembre 2026, **avec une réserve** : après recalage, le score de confiance reste mal calibré
sur Messidor-2 (ECE 0,075 pour un objectif de 0,05, atteint sur DeepDRiD et IDRiD). Il ne se lit pas comme
une probabilité sur un nouveau site.

- [x] **Zones suspectes** (`predict.py --explain`) : critères atteints sur DDR pour les exsudats durs et les
  cartes ; la segmentation par case fait mieux que l'occlusion, aussi sur TJDR, base d'un autre centre.
  [Exsudats](plans/localisation_externe.md), [occlusion](plans/occlusion_externe.md),
  [cartes](plans/cartes_explain.md)
- [x] **Carte de lésions v2** : gain sur la v1 confirmé sur FDR26 (+0,019 [+0,009 ; +0,028]). Elle ne
  distingue pas les stades légers. [Détail](plans/carte_lesions_v1_v2_fdr26.md)
- [x] **Score de confiance** : bien calibré sur RFMiD et ODIR, pas hors site. La zone « à revoir » aide pour
  le mélanome, pas pour la rétinopathie. Le compromis par maladie reste une décision médicale.
  [Détail](CONFIANCE.md), [plan](plans/score_de_confiance.md)
- [x] **Seconde indication, dermatologie** (9 nov.) : PanDerm devance DINOv2-L de +0,037 [+0,030 ; +0,043]
  sur le test d'ISIC 2019. [Détail](DERMATOLOGIE.md)
- [x] **Confirmation de RETFound-Green face à RETFound** : confirmée sur trois bases sur quatre, les trois indépendantes
  (Messidor-2, DeepDRiD, FDR26 ; pas d'écart sur IDRiD). DDR ne compte pas : elle fait partie du
  pré-entraînement de Green. [Résultats](RESULTATS.md#résultats)
- [x] **Dépistage hors site** : sensibilité de 0,946 sur DeepDRiD et 0,832 sur Messidor-2, mais 0,621 sur
  FDR26 et 0,758 sur Jichi, critère **non atteint**. Le seuil est à vérifier sur chaque site.
  [FDR26](plans/fdr26.md), [Jichi](plans/jichi.md), [procédure d'adaptation](ADAPTATION_SITE.md)

## J90 — Modularité démontrée (30 janvier 2027)

- [x] **Socle sur deux modalités, rétine et peau** (26 nov.) : six critères remplis, contrôle de bout en bout
  sans aucune décision changée. [Détail](MODULARITE.md#validation-sur-deux-modalités-26-novembre-2026)
- [x] **Tête peau servie** (PanDerm, ISIC 2019) : dermoscopie seulement, seuil du mélanome figé à 0,0612.
  Critère externe **non atteint** sur ISIC 2020 (mélanome 0,811 [0,788 ; 0,829], borne basse attendue
  à 0,80). [Détail](DERMATOLOGIE.md), [périmètre](plans/perimetre_peau.md)
- [x] **Limites de la tête peau** : moins fiable chez les 40 ans ou moins et sur peau plus foncée ; inadaptée aux photos
  de smartphone (AUROC « cancer » 0,594, critère **non atteint**).
  [Sous-groupes](plans/sous_groupes_phototypes.md), [photos](plans/photos_cliniques.md),
  [relecture d'un dermatologue](plans/relecture_dermatologue.md)
- [x] **Références simples** (25 nov.) : en rétine, l'apport du modèle spécialisé sur un modèle généraliste
  n'est **pas démontré** sur RFMiD ; en peau, l'image apporte nettement plus que l'âge, le sexe et le site.
  [Détail](plans/references_simples.md)
- [x] **Valeur ajoutée face à l'existant** (priorité fixée le 17 déc.) : mesurée sur Jichi le 20 déc.,
  **pas de supériorité** ; un réseau classique réentraîné classe mieux (AUROC 0,906 contre 0,803).
  Peau (24 déc.) : jeu égal sur DERM12345, puis sur 17 671 dermoscopies jamais lues, **aucune valeur
  ajoutée démontrée** (fausses alertes 23,8 contre 24,9 pour 100, AUROC du mélanome 0,915 contre 0,918).
  [Plan et résultat](plans/valeur_ajoutee.md), [systèmes autorisés](plans/comparaison_existant.md),
  [peau](plans/valeur_ajoutee_peau_isic_inedit.md)
- [x] **Calibration de K1** (29 déc., passage unique) : score brut sous 0,05 d'ECE sur trois bases sur
  six ; après un recalage sur le site, les cinq bases testées sont sous 0,05, avec un gain établi sur trois. Le score reste affiché comme un
  score. [Plan et résultat](plans/k1_calibration.md)
- [x] **Outil de recalage par site** disponible. Seuil candidat inactif par défaut,
  validation sur d’autres patients et sauvegarde de la version précédente. Seuil recommandé
  (30 déc.) : le seuil fixé d'avance de K1, qui manque le moins de cas.
  [Guide de recalage](guide/prediction.md#probabilité-et-seuil-recalés-sur-un-site).
- [ ] **Confirmer K1 par patient** sur une nouvelle cohorte autorisée, avec appareils et refus
  documentés. Les [résultats actuels](plans/k1_par_patient.md) portent sur des bases connues.
- [x] **Pilote et modèle décidés** le 29 décembre : K1 pour la version de recherche, pilote
  rétrospectif K1 en premier, glaucome en démonstration locale. [Décisions](REPONSE_DEMANDES_23_DEC.md#huit-décisions-du-29-décembre).
- [x] **Réduire les fausses alertes** (priorité du 17 déc.) : piste B arrêtée le 22 déc. ; RETFound-Green
  adapté (G) sous les critères sur MMRDR le 24 ; le modèle classique K1, à seuil fixé d'avance, réduit
  les fausses alertes sur trois bases dont une jamais lue, pas sur le Paraguay (plus d'alertes, meilleure
  détection) : **K1 servi depuis le 29 déc., seuil à vérifier sur chaque site** ([Paraguay](plans/k1_paraguay.md)).
  [Piste B](plans/tete_riche.md), [G](plans/adaptation_green.md), [K1](plans/k1_depistage.md)
- [x] **Données indépendantes** (priorité du 17 déc.) : BRSET abandonnée (accès payant) ; MMRDR
  (23 déc.), SUSTech-SYSU et Paraguay (24 déc.), bases publiques jamais lues, évaluées en passage unique.
  [G sur MMRDR](plans/adaptation_green.md), [K1 sur SUSTech-SYSU](plans/k1_depistage.md)
- [x] **Troisième indication** : glaucome retenu le 11 décembre comme démonstration de modularité, confirmé
  le 29 décembre, en local. [Note J90](NOTE_SYNTHESE_J90.md), [choix](TROISIEME_INDICATION.md), [plan](plans/glaucome.md)
- [x] **Données TSA/rétine** : AI-Hub est réservé aux demandeurs coréens et l'équipe de Yonsei a refusé le
  30 novembre ; CUHK, relancé le 30 novembre, n'a pas répondu. Piste close à J90 faute de données
  (décision du 29 décembre), reprise seulement si une réponse arrive.

L'historique détaillé de chaque étape est dans les documents liés et dans les
[versions précédentes de cette page](https://github.com/sumarc183-design/visual-health-platform/commits/main/docs/ROADMAP.md).
