# Roadmap Visual Health

État au 3 décembre 2026. Échéances fixes : J30 le 1er décembre 2026,
J60 le 31 décembre 2026 et J90 le 30 janvier 2027.

## J30 — Socle (1er décembre 2026)

> Atteint au sens « première baseline » (4 nov.). Pas encore un socle
> opérationnel : contrôle qualité limité au flou et à la résolution (seuil
> de flou calibré le 5 nov.), routage de modalité non entraîné à la date de l'audit du
> 4 novembre (entraîné et évalué depuis le 9 nov., voir plus bas). Commande de prédiction sur image nouvelle
> (`predict.py`) livrée et vérifiée avec les vrais poids le 4 novembre.

- [x] Contrôle qualité (flou, résolution) implémenté : sonde sur un échantillon, sans filtrage ; sur le fichier d'origine depuis le 4 nov. ; seuil de flou calibré le 5 nov. (4,16 : flou franc détecté à 79-90 %, ~2 % d'ODIR signalé ; ne détecte pas les autres défauts de qualité)
- [x] Backbone RETFound intégré (embeddings figés)
- [x] Premier classifieur fond d'œil sur RFMiD/ODIR, première AUROC (2026-11-03, tête figée : RFMiD 0,858 en validation et 0,832 sur le test officiel ; ODIR 0,845 en étiquettes par œil, 0,806 en étiquettes patient)
- [x] Explicabilité sur les vraies prédictions (2026-11-03) : Grad-CAM peu fiable sur ce ViT, remplacé par l'occlusion ; raccourci d'acquisition détecté sur la DMLA d'ODIR
- [x] Protocole d'évaluation (2026-11-03) : IC à 95 % par bootstrap (patients pour ODIR, images pour RFMiD), prédictions sauvegardées, comparaison appariée entre variantes, test ODIR mis de côté (70/15/15), cache d'embeddings
- [x] Prétraitement commun `crop-mask` (2026-11-04) : +0,020 d'AUROC sur ODIR (significatif), neutre sur RFMiD, raccourci DMLA réduit sur les exemples examinés (92 % → 5 % de l'effet hors rétine) ; test final : RFMiD 0,846, ODIR 0,848
- [x] Tête (2026-11-04) : balayage de 24 configurations × 6 durées (régularisation, pondération des classes rares, standardisation, 5 à 50 epochs), sur la validation seulement : pas de gain démontré (+0,003 RFMiD, +0,007 ODIR au mieux, maxima biaisés vers le haut). Archivé : `scripts/sweep_head.py`, `results/sweep_head_*.json`. Tête inchangée
- [x] Contrôle qualité au-delà du flou et de la résolution : définir des défauts
  annotés et mesurer leur détection avant d'ajouter des règles de rejet.
  Diagnostic descriptif d'exposition préparé et exécuté le 9 novembre sur
  120 images du train ODIR ; [protocole et limites](QUALITE_EXPOSITION.md).
  Étude de 463 images réelles et 24 préannotations visuelles provisoires :
  aucun gain de détection avec l'union luminosité/flou aux seuils fixés ;
  seulement 2 patients « low image quality » en validation. Relecture humaine
  et annotations spécifiques encore nécessaires ; aucune nouvelle règle de rejet.
  Relecture humaine faite le 9 novembre (36 images, série équilibrée) : les mots-clés
  d'ODIR concordent avec ce qu'un humain voit. Détecteur appris sur défauts simulés :
  aucun gain démontré sur les vrais défauts.
  Détecteur appris sur de vrais défauts (10 nov.) : repère la poussière, pas les
  défauts généraux, faute d'exemples ; il faut plus d'images annotées.
  Appris sur les notes d'experts de DeepDRiD (10 nov.) : repère 67 % des images de
  qualité insuffisante (5 % pour le détecteur actuel) et la plupart des défauts graves,
  mais avec beaucoup de fausses alertes ; candidat pour un avertissement, pas un rejet.
  20 nov. : question au tuteur pour le Point du 25-11 : l'ajouter à `predict.py` en
  avertissement « qualité douteuse » (seuil 0,989 : 10 % de fausses alertes, 40 % des images
  insuffisantes signalées) ? Rien de branché d'ici là.
  Comparaison exploratoire des modèles (20 nov.) : Green et RETFound ne font pas mieux que
  DINOv2-B sur la validation (critère non atteint), signal favorable à Green en seconde lecture.
  Validation sur DDR, base indépendante (20 nov.) : critères atteints. AUROC « non gradable »
  0,80 [0,79 ; 0,82], 17 % de fausses alertes au seuil 0,989, mais 44 % sur les rétinopathies
  proliférantes : un avertissement seulement, jamais un blocage.
  Seconde lecture : 1 alerte sur 4 est une vraie image ingradable (VPP 0,26), scores non
  calibrés, dépistage pas moins bon sur les images signalées (DeepDRiD).
  23 nov. (Kaggle) : le contrôle actuel repère 13 % des images non gradables de DDR avec
  0,3 % de fausses alertes, le détecteur 67 % avec 17 % (AUROC +0,115 [+0,090 ; +0,140]) :
  complémentaires. Relecture de 24 planches sur 105 : une partie des fausses alertes au
  stade 4 montre un vrai défaut ; cartes d'occlusion pour moitié hors de la rétine.
  Point du 25-11 : accordé en simple avertissement (`predict.py --quality-warning`), avec le
  message « visibilité réduite, à vérifier » révisé après la relecture d'un ophtalmologiste.
  Fait sous cette forme (26 nov.) : avertissement désactivé par défaut, jamais de rejet ;
  une seule implémentation du détecteur pour `predict.py` et les validations DDR. Non validé
  pour les défauts légers.
- [x] Identification de modalité : routeur entraîné et évalué le 9 novembre
  (DINOv2-B figé, plan fixé avant le run) : 499/500 fonds d'œil, 499/500 dermoscopies
  et 500/500 photos ordinaires bien routés sur d'autres sources. Critère « aucune
  erreur croisée » non atteint (un fond d'œil pathologique envoyé en dermoscopie) ;
  intégration à `predict.py` comme garde-fou à décider avec le tuteur
  ([détails](MODALITE.md)). Protocole 2 (10 nov.) : aucune des 756 images médicales
  jamais vues (OCT, échographie, scanner) mal routée ; même erreur croisée résiduelle.
  Test sur les 3 200 fonds d'œil de RFMiD (11 nov.) : erreur rare (0,08 % des images
  malades) et concentrée sur la hyalose astéroïde (2 images AH sur 25).
  Photos de peau sans dermatoscope (12 nov., SLICE-3D, 6 294 images) : aucune envoyée en
  fond d'œil, mais 91-92 % prises pour des dermoscopies : le type de photo doit rester déclaré.
  Décision du tuteur (12 nov.) : avertir. Actif par défaut dans `predict.py` (`--no-modality-check` pour le désactiver). Fait sous cette forme : avertissement, jamais de blocage ; le critère « aucune erreur croisée » reste non atteint.
  2 déc. (plan validé, passage unique, [résultat](plans/routeur_photos_peau.md)) : sur PAD-UFES-20, les photos cliniques de MILK10k et DDI, 99,3 %, 99,6 % et 86,9 % des photos envoyées à la dermoscopie ; critère non atteint. Le routeur reconnaît la peau, pas le dermatoscope : `predict.py --skin` exige donc la déclaration `--dermoscopie` (plan validé le 2 déc.).

## J60 — Localisation (31 décembre 2026)
**Jalon validé le 11 décembre 2026, avec une réserve** : le score de confiance reste mal calibré sur
Messidor-2 après recalage (ECE 0,075, objectif 0,05 atteint sur DeepDRiD et IDRiD) ; il ne se lit pas
comme une probabilité sur un nouveau site.

- [x] Carte de lésions v2 servie le 10 déc., confirmée sur FDR26 le 11 déc. (écart d'AUROC v2 − v1 +0,019 [+0,009 ; +0,028], [résultat](plans/carte_lesions_v1_v2_fdr26.md)) ; les stades légers ne sont pas distingués.
- [x] Localisation/segmentation des zones suspectes (6 nov., première mesure sur IDRiD) : occlusion contre masques d'experts, segmentation par case sur tokens de patch, RETFound et Green ; disque optique AP 0,919, exsudats durs 0,651 (Green, 27 images de test). Intégrée à `predict.py --explain` le 20 nov. (mêmes cartes que la mesure). Validation externe sur DDR (2 déc., plan validé, passage unique, 757 images, [résultat](plans/localisation_externe.md)) : segmentation par case des exsudats durs, Green AP 0,447 contre 0,027 pour la position, critère atteint ; valide la segmentation par case. Cartes d'occlusion de `--explain` sur DDR (4 déc., plan validé, passage unique, [résultat](plans/occlusion_externe.md)) : Green, écart à la position +0,123 [+0,111 ; +0,136], critère atteint, mesure non aveugle (DDR dans le pré-entraînement de Green). Seconde planche de `--explain` (4 déc., plan validé, passage unique, [résultat](plans/cartes_explain.md)) : segmentation par case, AUROC au pixel 0,859 sur IDRiD test et 0,855 sur DDR contre 0,657 et 0,673 pour l'occlusion, critère atteint ; retrouvé sur TJDR, base aveugle d'un autre centre (0,835 contre 0,741, écart +0,093 [+0,044 ; +0,138]).
- [x] Seconde indication amorcée (9 nov., dermatologie sur ISIC 2019) : PanDerm,
  DINOv2-L et DINOv2-B figés ; gain principal d'AUROC macro de PanDerm sur
  DINOv2-L +0,037 [+0,030 ; +0,043] sur le test officiel. Sonde linéaire uniquement,
  recouvrement de préentraînement possible ; [résultats et réserves](DERMATOLOGIE.md#résultats).
- [x] Score de confiance calibré (4 nov. : ECE ≈ 0,02-0,03 sur RFMiD et ODIR ; 26 nov., plan validé, passage unique : une zone « à revoir » autour du seuil aide pour le mélanome sur MILK10k, pas pour la rétinopathie ; score rétine mal calibré hors site, ECE ≈ 0,11 ; [résultat](plans/score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026)). Le compromis par maladie reste une décision médicale.
  Compromis par maladie préparés le 10 nov. pour aider ce choix ([CONFIANCE.md](CONFIANCE.md)).

- [x] Protocole de confirmation daté avant toute nouvelle lecture (audit du 6 nov.) : variantes figées, et lot de patients EyePACS encore jamais examinés. Les bases actuelles sont exploratoires.
  EyePACS limité à sa compétition : cohortes de remplacement comparées le 11 nov. (DDR proposée, BRSET en second ; [droits](DROITS_DONNEES.md#cohorte-de-confirmation--candidates-11-novembre-2026)).
  Fait le 12 nov. sur DDR (plan du 11) : Green − RETFound +0,139 [+0,130 ; +0,149], confirmé ([README](../README.md#résultats)). BRSET reste possible en seconde confirmation. **13 nov. : DDR fait partie du pré-entraînement de Green, confirmation à refaire sur une base vue par aucun des deux modèles (IDRiD, Messidor-2, BRSET).** 13 nov. : IDRiD, pas d'écart (−0,001 [−0,017 ; +0,014]). 7 déc. : FDR26 (Maroc, plan validé, passage unique, [résultat](plans/fdr26.md)) : Green − RETFound +0,073 [+0,046 ; +0,101], confirmé sur trois bases indépendantes sur quatre ; dépistage, sensibilité 0,621 [0,598 ; 0,644], critère non atteint, seuil à vérifier sur chaque site. **16 nov. : Messidor-2 (principale), Green − RETFound +0,080 [+0,048 ; +0,111], confirmé ; dépistage : sensibilité 0,832 [0,802 ; 0,859].** **20 nov. : DeepDRiD (troisième base), +0,035 [+0,017 ; +0,056], confirmé ; dépistage : sensibilité 0,946 [0,928 ; 0,961]. Green confirmé sur deux bases indépendantes sur trois.** Le tuteur garde Green par défaut (20 nov.).

## J90 — Modularité démontrée (30 janvier 2027)
- [x] Socle modulaire validé sur 2 modalités (rétine + dermato) : 26 nov., plan validé par le tuteur, six critères remplis ; contrôle de bout en bout sur base externe (Messidor-2, MILK10k, 40 images : écart ≤ 1,6×10⁻⁶, aucune décision changée) ([note](MODULARITE.md#validation-sur-deux-modalités-26-novembre-2026))
  Amorcé le 12 nov. : `predict.py` accepte une tête peau (DINOv2-B, ISIC 2019, même modèle que le routeur) ; type d'image déclaré par la tête, routeur en avertissement. Seuils peau (13 nov.) et contrôle qualité peau (13 nov.) faits. Validation externe : ISIC 2020, AUROC mélanome 0,788 [0,765 ; 0,808], critère (≥ 0,80) non atteint ; MILK10k : l'ajout d'ISIC 2020 gagne sur le mélanome mais perd sur BCC et nævus, tête servie gardée (décision au tuteur). 18 nov. : tête PanDerm, ISIC 2020 mélanome 0,811 [0,788 ; 0,829], critère encore non atteint (borne basse sous 0,80) ; MILK10k, PanDerm − tête servie +0,044 [+0,029 ; +0,058], confirmé ([DERMATOLOGIE](DERMATOLOGIE.md#tête-panderm-en-validation-externe-18-novembre-2026)). 19 nov. : tête PanDerm apprise sur ISIC 2019 + ISIC 2020, base externe DERM12345, mélanome 0,953 [0,937 ; 0,967], **critère atteint** ; ISIC 2020 n'apporte rien au mélanome et dégrade le nævus ([DERMATOLOGIE](DERMATOLOGIE.md#tête-panderm--isic-2020-sur-derm12345-19-novembre-2026)). **20 nov. : décision du tuteur, P servie** (PanDerm, ISIC 2019 seul, seuil « sensibilité », aide en dermoscopie) : `predict.py --skin`.
  Références simples (plan validé le 25 nov., [résultats](plans/references_simples.md#résultat-passage-unique-du-25-novembre-2026)) : en rétine, Green − DINOv2-B généraliste +0,008 [−0,015 ; +0,035] sur RFMiD, **apport du modèle spécialisé non démontré** ; en peau, PanDerm − profil seul +0,226 [+0,209 ; +0,240], l'image apporte nettement plus que l'âge, le sexe et le site.
  Sous-groupes (plan validé le 26 nov., [résultats](plans/sous_groupes_phototypes.md#résultat-passage-unique-du-26-novembre-2026)) : tête peau moins fiable pour le mélanome chez les 40 ans ou moins (ISIC −0,043, MILK10k −0,136) et sur peau plus foncée (MILK10k −0,103) ; peau très foncée : sur photos cliniques (DDI, 30 nov.), sans écart démontré mais tête proche du hasard partout, dermoscopie non évaluée ; rétine ODIR sans écart net ; rétinopathie non découpable (pas d'âge ni de sexe).
  PAD-UFES-20 (photos de smartphone) : l'ancienne tête DINOv2-B ne transfère pas (−0,214 d'AUROC macro face à une tête apprise sur place) ; PanDerm mesurée le 30 nov. (plan validé, [résultat](plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)) : AUROC « cancer » 0,594 contre 0,924 pour une tête apprise sur place, critère non atteint ; usage réservé à la dermoscopie.
  Relecture dermatologue (30 nov., 20 cas en aveugle, [résultat](plans/relecture_dermatologue.md#résultat-lecture-du-30-novembre-2026)) : mélanome envisagé pour 9 mélanomes sur 10 et 5 autres lésions sur 10, aucune conclusion sur l'image seule ; relecture exploratoire d'un seul lecteur ; message de la zone « à revoir » et limite d'usage réécrits.
  Périmètre peau décidé avec le tuteur (2 déc., [décision](plans/perimetre_peau.md)) : dermoscopie seulement, seuil du mélanome figé (0,0612) ; `predict.py --skin` exige `--dermoscopie` ([plan](plans/declaration_dermoscopie.md)), scores inchangés (contrôle de bout en bout, écart ≤ 1,6×10⁻⁶).
- [ ] Dossier d'accès AI-Hub (étude TSA/rétine) avancé
  AI-Hub réservé aux demandeurs coréens : l'équipe de Yonsei, sollicitée comme partenaire et pour ses propres données, a refusé le 30 nov. (pas de consentement au transfert hors de Corée). Reste CUHK (ARIA), relancé le 30 nov., sans réponse.
- [ ] Note de synthèse pour arbitrage de la 3e indication (**glaucome retenu le 11 déc.**, confirmation à J90 ; [note J90](NOTE_SYNTHESE_J90.md) complète ; brouillon du 26 nov., critères validés par le tuteur : [TROISIEME_INDICATION.md](TROISIEME_INDICATION.md))
  Glaucome évalué le 27 nov. (critère principal atteint sur ODIR, [plan](plans/glaucome.md)) ; Fabry : réponse et protocole envoyés le 30 nov. ; échéance du 15 déc. pour une 3e indication (décision du tuteur, 2 déc.), sinon note d'arbitrage à J90.
