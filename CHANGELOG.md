# Changelog

Format : [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/). Versions
selon [SemVer](https://semver.org/lang/fr/).

## [Non publié]

- Seuil recommandé (30 décembre) : le seuil fixé d'avance de K1, qui manque le moins de cas au prix
  de fausses alertes. Le seuil propre au site reste possible, sans être recommandé.
- Offre (31 décembre) : fiche produit, présentation courte, exemple de rapport et pilote K1
  décrivent l'évaluation au seuil recommandé (cas manqués et charge de relecture) ; le seuil propre
  au centre devient une comparaison facultative.
- Contact : sumarc183@gmail.com pour une évaluation, les poids de K1 ou un partenariat ; adresse
  universitaire pour la recherche. Les poids ne se demandent plus par une issue publique.
- Démo : l'avertissement K1 désigne le seuil servi comme recommandé ; scores et seuils avec une
  virgule décimale, seuils à quatre décimales ; libellés simplifiés ; nouvelle capture.
- README : proposition de valeur en tête, résumé anglais réécrit, section Contact.
- Documents publics : jalons internes retirés des titres et des critères (« critère fixé
  d'avance »). Les plans d'analyse, les résultats archivés et les scripts qui les produisent
  restent inchangés.
- Figure principale du README : carte des zones suspectes servie avec K1 sur quatre images
  IDRiD de test, à côté des masques d'experts (`scripts/figure_zones_suspectes.py`), avec sa
  légende ; légende des couleurs et échelle ajoutées à la planche d'étude de RESULTATS.

## [1.7.0rc1] — 2026-12-30 (préversion)

### Version candidate 1.7.0rc1 · 28 et 29 décembre 2026

- K1 retenu le 29 décembre pour le dépistage de la rétinopathie ; V reste disponible par `--head`.
- Démo : tous les calculs passent par un seul fil. Avant, chaque demande laissait derrière elle
  les fils de calcul de PyTorch ; le test de charge du 29 décembre a fini en `MemoryError` après
  environ 230 analyses (2 965 fils). Après correction : 300 demandes sur 300, 4 en parallèle,
  nombre de fils et mémoire stables.
- Démo : « Ignorer cette analyse » arrête le calcul sur le poste, et plus seulement l’affichage.
  Une analyse en attente n’est pas calculée ; la carte d’occlusion (environ 1 min) s’arrête au lot
  suivant (0,4 s après la demande sur le PC du projet).
- `demo.py --precharger` : modèles et routeur chargés avant l’ouverture de la page ; première
  analyse de rétine en 1,8 s au lieu de 17 s sur le PC du projet. Temps et mémoire mesurés par
  usage dans le [guide d’installation](docs/guide/installation.md#poste-mesuré--temps-et-mémoire).
- Dépistage patient limité à deux yeux exploitables. Suspension des décisions douteuses.
  Le repère par image de grade ≥ 2 précise les seuils nominal et effectif.
- Recalage v3 avec seuil inactif avant validation sur d’autres patients. Les fichiers v2
  expérimentaux doivent être recréés. Les fichiers v1 gardent leur usage de probabilité seule.
- Contrôle de l’appariement sur les deux lots et intervalles de validation par rééchantillonnage
  des patients. La recherche automatique des tests se limite au dossier `tests/`.
- Démo partiellement installable, détection de doublons et suppression ciblée des clichés.
  Contrôle des fichiers par `vh-check`, recette en navigateur, protection des exports locaux.
- Comparaison des seuils K1 sur les mêmes 719 images du Paraguay. Le seuil local réduit
  les fausses alertes et augmente les omissions. Détail dans la note commerciale.

### Ajouté
- Démo (30 déc.) : politique de sécurité du contenu (aucune ressource extérieure, seuls les scripts
  de la page, par empreinte), `X-Frame-Options`, `nosniff` et `Referrer-Policy` ; vérifié dans Chrome.
  `SECURITY.md` décrit ces protections et la faille connue de Pillow 13.0.0 (`ImageMath`, non utilisé).
- Guide (30 déc.) : démo sur un téléphone Android par USB (`adb reverse`) ; poids de K1 sur demande.
- Glossaire (30 déc.) : les jalons J30, J60 et J90.
- CI (30 déc.) : Python 3.12 testé aussi sous Linux.
- README : ligne « Score de K1 » (calibration du 29 déc.) dans « En bref » ; fiche produit : la calibration est « nettement améliorée » par un réglage sur le site sur 3 bases sur 5, pas « lisible » sur 3 sur 5 seulement (elle l'est sur les cinq après réglage).
- Images très grandes : au-delà de la limite de Pillow, l'image est refusée comme « trop grande », avec la limite, au lieu de « illisible » ; vérifié sur une image de 20 000 × 20 000 pixels. Une image de 9 500 × 9 500 pixels est analysée.
- Note J90 : section « Validations impossibles avant J90 » — patient sur cohorte jamais lue, stade ≥ 2 par patient, appareil, âge et sexe pour la rétine, calibration de K1 sur un site nouveau, relecture clinique, autre poste et téléphone ; chacune avec sa raison et ce qui la rendrait possible.
- Guide d'installation : procédure de mise à jour dans un nouvel environnement et de retour à la version précédente (ancien environnement ou wheel 1.6.0, V par `--head` dans 1.7.0rc1, recalage `.previous`), commande de V vérifiée le 29 déc.
- Supports commerciaux (29 déc.) : fiche produit d'une page, exemple de rapport agrégé remis à un centre (chiffres du Paraguay déjà publiés, base déjà lue) et présentation de 10 minutes ; recherche uniquement (`docs/FICHE_PRODUIT.md`, `docs/EXEMPLE_RAPPORT_SITE.md`, `docs/PRESENTATION_COURTE.md`).
- Seuils par image (`load_thresholds`) : JSON illisible, section « classes » absente, classe sans « insufficient_evidence » ou sans « threshold », seuil booléen, textuel ou non fini refusés avec un message clair ; un seuil booléen valait 1 jusqu'ici. Les six têtes servies chargent toujours leurs seuils vérifiés.
- Décisions du 29 décembre (huit propositions validées) : K1 retenu pour la version de recherche avec V comme comparateur, seuil local fixé avec le site, grade ≥ 2 exploratoire, décision patient sur deux yeux, glaucome en démonstration locale, pilote K1 en premier, pistes sans données closes à J90, diffusion de recherche ; README, fiche modèle, note J90, feuille de route, pilotes, troisième indication et note commerciale mis à jour ; lien OPHDIAT injoignable remplacé par l'article publié.
- Calibration propre à K1 (29 déc., passage unique après le plan) : score brut calibré sur MMRDR, SUSTech-SYSU et le Paraguay (ECE 0,022 à 0,039), pas sur DeepDRiD, Messidor-2 ni Jichi (0,067 à 0,077, scores trop tranchés) ; aucun recalage global ne convient partout ; recalage par site efficace sur MMRDR, SUSTech-SYSU et Messidor-2 ; le score reste affiché comme un score (`results/k1_calibration.json`, `docs/plans/k1_calibration.md`).
- Plan de la calibration propre à K1 (29 déc., avant tout calcul) : score brut, recalage global appris sur la validation EyePACS de K1 et recalage par site sur six bases déjà lues, ECE ≤ 0,05 comme pour Jichi ; passage unique (`docs/plans/k1_calibration.md`, `scripts/k1_calibration.py`, `tests/test_k1_calibration.py`).
- Typographie (28 déc.) : points de suspension « … » au lieu de « ... » dans `docs/DERMATOLOGIE.md`, `docs/QUALITE_EXPOSITION.md` et `docs/USE_CASES.md`.
- Réponse aux demandes du 23 décembre (28 déc.) : section « Prêt pour les décisions » (K1 et seuil par site, seuil « à adresser », décision par patient avec K1 et son résultat, validation par patient toujours sans base jamais lue) ; état avant la version candidate (`docs/REPONSE_DEMANDES_23_DEC.md`).
- Décision par patient avec K1 (28 déc., passage unique après le plan) : critères atteints sur DeepDRiD, gain de spécificité B − A +0,184 [+0,131 ; +0,248], sensibilité de B 0,985 [0,971 ; 0,997] ; Messidor-2 dans le même sens ; moins spécifique que la règle B avec V sur DeepDRiD (0,319 contre 0,577), plus sensible (`results/dr_screening_patient_k1.json`, `docs/plans/k1_par_patient.md`).
- Plan de la décision par patient avec K1 (28 déc., avant tout calcul) : règle B (moyenne par œil, maximum des deux yeux), seuil fixé sur la validation EyePACS de K1, mêmes critères que pour le dépistage précédent sur DeepDRiD, Messidor-2 en confirmation ; passage unique (`docs/plans/k1_par_patient.md`, `scripts/k1_par_patient.py`).
- K1 prêt à servir (28 déc., dépistage servi inchangé) : `src/models/convnext_backbone.py` (corps ConvNeXt-Tiny figé, architecture et taille d'image vérifiées), `scripts/save_k1_head.py` (dernière couche dans `heads/dr_screening_k1_head.pt`, seuil 0,0452 à sensibilité 0,90 sur la validation EyePACS, lié par l'empreinte de la tête), `Predictor` accepte `convnext` et peut charger RETFound-Green à part pour la carte des lésions. Corps puis tête redonnent K1 entier (écart 0) ; poids de K1 hors dépôt.
- README (28 déc., audit du 24 au soir) : écart de fausses alertes de la peau dit non concluant dans le résumé anglais ; la démo demande les poids ; seuil de Jichi choisi sur la moitié « test » pour comparer, pas le seuil servi ; unités sur chaque ligne du tableau du seuil fixé d'avance (Paraguay 17,4 et 21,7 fausses alertes pour 100 images).
- `scripts/recaler_site.py` (28 déc., audit du 24 au soir) : identifiants comparés sans les espaces autour ; refus d'un patient vide, d'une probabilité non finie ou hors de [0, 1] et d'un même contenu sous deux noms ; nombre d'images appariées affiché ; paramètres vérifiés (finis, pente positive) à l'écriture et à la lecture ; brouillon relu avant de remplacer un recalage existant.
- Recalage par site (28 déc., audit du 24 au soir) : aucune probabilité recalée pour une image que le routeur signale d'un autre type, dans la démo comme dans `predict.py`, qui le dit ; ces images étaient déjà exclues de l'apprentissage du recalage.
- Démo (28 déc., audit du 24 au soir) : l'œil est pris à l'envoi de l'image ; un résultat arrivé après « Nouveau patient » est ignoré, sans être ajouté au dossier ; bouton « Retirer la dernière image » ; titre « un seul œil fourni » ou « deux yeux » ; badge « type d'image à vérifier » quand le routeur doute. Dix scénarios de la page testés sous Node (ignorés sans Node).
- Vitesse (24 déc., finition) : temps de `predict.py` remesurés étape par étape sur le PC sans GPU, sous la seconde par image routeur compris, conformes aux temps publiés ; aucune accélération entreprise (`docs/ADAPTATION_SITE.md`).
- `predict.py` (24 déc., finition du code servi) : `main()` de 260 lignes découpé en fonctions (options, contrôle des options, provenance, routeur, analyse d'une image, écriture du JSON). Sorties identiques avant et après sur six cas (dépistage sur deux yeux avec avertissement qualité et cartes, peau avec zone « à revoir », glaucome, image illisible, deux options refusées) : texte, JSON hors horodatage, codes de sortie et cartes PNG à l'octet près ; 164 tests réussis.
- Page GitHub (24 déc., finition de l'interface) : formulaires de ticket « problème de reproduction » et « proposition de collaboration », sans image ni donnée de patient ; `SECURITY.md` (signalement hors ticket public) et `CONTRIBUTING.md`.
- README raccourci (24 déc., finition de l'interface) : accès rapide en tête, résumé anglais à jour (peau et réseau classique), tableau « Face à l'existant » à la place de quatre paragraphes, section licences réduite (BRSET, abandonnée, retirée de la liste) ; 205 → 180 lignes.
- README daté du 24 décembre, paragraphes G et K1 coupés à 100 caractères, paragraphe de la peau face au modèle classique ajouté (24 déc., audit du 24, P2-3).
- Résultat de la peau sur dermoscopies jamais lues reporté (24 déc.) dans `docs/RESULTATS.md`, `docs/DERMATOLOGIE.md`, la réponse aux demandes du 23 décembre, la note J90, la feuille de route, et dans la note de valeur commerciale (nouvelle section « Et la peau », audit du 24, P2-2).
- Valeur ajoutée de la tête peau sur des dermoscopies jamais lues, résultat (24 déc., passage unique, publié tel quel, `results/valeur_ajoutee_peau_isic_inedit.json`) : 17 671 images, 1 876 mélanomes ; à sensibilité 0,90, 23,8 fausses alertes pour 100 non-mélanomes pour PanDerm contre 24,9 pour KP1 (−1,0 [−4,0 ; +1,9]) ; AUROC du mélanome 0,915 contre 0,918 (−0,002 [−0,010 ; +0,006]) : aucune valeur ajoutée démontrée. AUROC macro en faveur de KP1 (sans verdict).
- Dossier de pilote : seconde source pour le réseau OPHDIAT (présentation SFE 2023), le site du réseau ne répondant pas le 24 décembre (audit du 24).
- `predict.py --help` et une option fausse répondent en 0,1 s au lieu de 20 s (24 déc., audit du 24, P2-4) : torch, timm et les modèles sont importés après la lecture des options ; prédictions et sortie identiques sur une image IDRiD et une dermoscopie ; test ajouté.
- Test de la planche des lésions accéléré, de 1 000 s à 14 s avec un seul fil (24 déc., audit du 24, P2-5) : occlusion remplacée par un résultat factice dans ce seul test, l'occlusion servie reste couverte par deux autres tests.
- BRSET signalée comme abandonnée le 23 décembre (accès PhysioNet non obtenu) dans `docs/DROITS_DONNEES.md` et `docs/QUALITE_EXPOSITION.md` (24 déc., audit du 24, P2-6).
- Passage unique sur les dermoscopies ISIC jamais lues, rendu sûr avant le calcul (24 déc., audit du 24, P1-2) : une collection sans mélanome est « non calculable » au lieu d'arrêter le rapport, valeurs non finies écrites vides, scores enregistrés hors dépôt avant toute mesure ; ajout daté au plan, tests.
- Valeur ajoutée de la tête peau sur des dermoscopies jamais lues, avant le calcul (24 déc., plan `docs/plans/valeur_ajoutee_peau_isic_inedit.md`) : `scripts/valeur_ajoutee_peau_isic_inedit.py` (étapes `preparer`, `representations` sans étiquettes, `rapport` en passage unique) ; fausses alertes à sensibilité 0,90 et AUROC du mélanome P − KP1, dans un ordre fixé, bootstrap par grappes ; tests sur données fictives.
- Plan pour démontrer la valeur ajoutée de la tête peau sur des dermoscopies jamais lues (24 déc., commité avant tout téléchargement, `docs/plans/valeur_ajoutee_peau_isic_inedit.md`) : collections ISIC 294, 469 et 482, images, lésions et patients déjà vus exclus (18 412 images, 1 926 mélanomes au repérage) ; P contre KP1 ; critère 1 fausses alertes à sensibilité 0,90, critère 2 AUROC du mélanome, dans un ordre fixé ; bootstrap apparié par patient, lésion ou image.
- Valeur ajoutée de la tête peau, résultat (24 déc., passage unique sur DERM12345, publié tel quel, `results/valeur_ajoutee_peau.json`) : AUROC du mélanome PanDerm 0,947, KP1 0,929, DINOv2-B 0,947 ; P − KP1 +0,017 [−0,007 ; +0,043], aucun écart démontré (« P ne bat pas KP1 ») ; à sensibilité 0,90, 13,8 fausses alertes pour 100 non-mélanomes pour P contre 22,3 pour KP1 (sans verdict). Réserve : empreinte du cache DINOv2 d'ISIC 2019 non vérifiable sur ce PC (KP3 sur le test ISIC 2019). Reporté dans les docs et la réponse aux demandes du 23 décembre.
- Réponse aux demandes du 23 décembre (24 déc., `docs/REPONSE_DEMANDES_23_DEC.md`) : adaptation de RETFound-Green, faux positifs, valeur ajoutée face aux modèles classiques et aux produits autorisés, validation indépendante, décisions à prendre ; aucune mesure nouvelle.
- Seuil recalé sur place au Paraguay, résultat (24 déc., passage unique, adaptation locale, publié tel quel, `results/k1_paraguay_seuil_local.json`) : seuils de V et K1 réglés sur 718 images, mesure sur 719 ; K1 3,2 fausses alertes pour 100 contre 13,6 pour V (écart −10,4 [−12,9 ; −8,1]), sensibilité 0,898 contre 0,884 ; avec 50 à 100 images annotées, même résultat (médianes 2,6 à 3,2 contre 13,2 à 13,6). Docs et note de valeur commerciale mises à jour.
- Seuil recalé sur place au Paraguay, avant le calcul (24 déc., plan `docs/plans/k1_paraguay_seuil_local.md`) : `scripts/k1_paraguay_seuil_local.py` (moitiés stratifiées, seuils de V et K1 sur « réglage », mesure sur « test », courbe selon le nombre d'images annotées), passage unique ; tests sur données fictives.
- Plan du seuil recalé sur place au Paraguay (24 déc., commité avant le calcul, `docs/plans/k1_paraguay_seuil_local.md`) : moitiés « réglage » et « test » stratifiées par stade, seuil de V et de K1 à sensibilité 0,90 sur la moitié « réglage », fausses alertes K1 − V sur la moitié « test » ; nombre d'images annotées nécessaire (50, 100, 200) ; statut adaptation locale.
- K1 et le dépistage servi sur la base du Paraguay, résultat (24 déc., passage unique sur une base jamais lue, publié tel quel, `results/k1_paraguay.json`) : 1 437 images, aucun doublon ; à seuil fixé, K1 détecte mieux (sensibilité 0,977 contre 0,908) mais donne plus de fausses alertes (21,7 contre 17,4 pour 100, écart +4,3 [+2,2 ; +6,4]) : critère non atteint sur cette base. « À adresser » : aucun modèle au niveau des repères publiés (K1 0,958 / 0,771). Docs et note de valeur commerciale corrigées : K1 réduit les fausses alertes sur trois bases sur quatre, son seuil est à vérifier sur chaque site.
- K1 et le dépistage servi sur la base du Paraguay, avant le calcul (24 déc., plan `docs/plans/k1_paraguay.md`) : `scripts/k1_paraguay.py` lit les catégories des annotations et les vérifie contre les dossiers, par image (pas d'identifiant patient), doublons exacts retirés ; critères « toute rétinopathie » et lecture « à adresser » aux seuils déjà fixés, passage unique ; tests sur données fictives.
- Plan de K1 et du dépistage servi sur une base du Paraguay jamais lue (24 déc., commité avant toute lecture, `docs/plans/k1_paraguay.md`) : Zenodo 4891308, 1 437 photos, CC BY 4.0 ; correspondance des 7 catégories fixée d'avance ; mêmes seuils, critères « toute rétinopathie » et lecture « à adresser » que les plans K1 ; statut externe indépendant.
- K1 sur le critère « à adresser », résultat (24 déc., passage unique, repère exploratoire, publié tel quel, `results/k1_a_adresser.json`) : au seuil « à adresser » fixé sur EyePACS, K1 atteint le niveau publié des produits autorisés sur SUSTech-SYSU (sensibilité 0,982, spécificité 0,921), pas sur MMRDR (0,946 / 0,705) ni Jichi (0,964 / 0,696) ; le dépistage servi n'y est sur aucune base. Note de valeur commerciale mise à jour.
- K1 sur le critère « à adresser », avant le calcul (24 déc., plan `docs/plans/k1_a_adresser.md`) : `scripts/k1_a_adresser.py` fixe les seuils B sur la validation EyePACS (V redonne son seuil servi), reprend les scores déjà calculés, mesure sensibilité « à adresser » et spécificités (stades 0 et 1, stade 0) sur MMRDR, Jichi (règle A par patient) et SUSTech-SYSU (stade 5 exclu), passage unique ; tests sur données fictives.
- Plan de K1 sur le critère des produits autorisés (24 déc., repère exploratoire, commité avant tout calcul, `docs/plans/k1_a_adresser.md`) : rétinopathie à adresser (stade ≥ 2), protocole du 18 décembre, seuils « toute rétinopathie » déjà fixés et seuils « à adresser » fixés sur EyePACS, sur MMRDR, Jichi et SUSTech-SYSU (stade 5 exclu) ; lecture fixée d'avance (bornes basses 0,87 en sensibilité, 0,85 en spécificité).
- Note de valeur commerciale du dépistage de la rétinopathie (24 déc., `docs/VALEUR_COMMERCIALE.md`) : résultats de K1 et de G face au dépistage servi et aux produits autorisés (critères différents), ce qu'on peut proposer aujourd'hui, ce qui manque pour un produit, deux décisions à prendre ; aucune mesure nouvelle.
- Plan de la valeur ajoutée de la tête peau, ajout daté (24 déc., avant toute lecture de DERM12345) : tolérance du contrôle « figer » de KP1 portée de 1e-3 à 1e-2 par score, avec en plus l'AUROC macro de validation égale à 1e-4 près à celle de Kaggle ; l'écart de 7,4e-3 constaté le 23 est le bruit de la demi-précision sur GPU (médiane 3,5e-6, AUROC identique au 5e chiffre) ; test des tolérances.
- K1 comme dépistage sur SUSTech-SYSU, résultat (24 déc., passage unique sur une base jamais lue, publié tel quel, `results/k1_sustech.json`) : 1 219 images, aucun doublon ; sensibilité 0,993 contre 0,978 pour V, fausses alertes 8,9 contre 11,6 pour 100 (écart −2,6 [−4,8 ; −0,7]). Les deux critères sont atteints ; sur trois bases, K1 détecte au moins autant et alerte moins que V à seuil fixé d'avance.
- K1 comme dépistage sur SUSTech-SYSU, avant le calcul (24 déc., ajout daté au plan `docs/plans/k1_depistage.md`) : base jamais lue (figshare 12570770, 1 219 photos, Chine, CC BY 4.0), échelle ICDR, « toute rétinopathie » = stade 1 à 5, par image (pas d'identifiant patient), doublons exacts retirés ; `scripts/k1_sustech.py` mesure V et K1 aux seuils fixés sur EyePACS, mêmes critères, passage unique ; tests sur données fictives.
- K1 comme dépistage, résultat (24 déc., passage unique, publié tel quel, `results/k1_depistage.json`) : aux seuils fixés sur EyePACS, K1 détecte plus et alerte moins que V sur les deux bases. MMRDR (par image) : sensibilité 0,962 contre 0,910, fausses alertes 21,8 contre 28,9 pour 100 (écart −7,1 [−7,9 ; −6,3]). Jichi « test » (par patient) : sensibilité 0,906 contre 0,827, fausses alertes 23,3 contre 28,6 pour 100 (écart −5,3 [−7,8 ; −2,7]). Les deux critères du plan sont atteints : proposer K1 comme dépistage servi, après accord. Statut externe exposé.
- K1 comme dépistage, avant le calcul (24 déc., plan `docs/plans/k1_depistage.md`) : `scripts/k1_depistage.py` fixe le seuil de K1 sur la validation EyePACS (coupe de la tête servie vérifiée), reprend les scores de K1 déjà calculés sur MMRDR et Jichi (clés et empreinte vérifiées), mesure V et K1 à leurs seuils fixes, bootstrap apparié (1 000 tirages, graine 42), passage unique ; tests sur données fictives.
- Plan du modèle classique K1 comme dépistage (24 déc., proposé, commité avant tout calcul, `docs/plans/k1_depistage.md`) : seuil de K1 fixé d'avance à sensibilité 0,90 sur la validation EyePACS, comme celui de V ; sur MMRDR (par image) et la moitié « test » de Jichi (par patient), condition d'usage (borne basse de la sensibilité ≥ 0,80) et fausses alertes K1 − V (borne haute < 0) ; statut externe exposé ; servir K1 demande un accord après le résultat.
- Étape 2 de G sur MMRDR, résultat (23 déc., passage unique sur une base jamais lue, publié tel quel, `results/green_etape2_mmrdr.json`) : 11 118 photos, par image, aucun doublon exact des bases déjà utilisées. AUROC V 0,866, G 0,906, K1 0,954 ; fausses alertes pour 100 images à sensibilité 0,90 : V 27,1, G 21,4, K1 6,8. Critère 1 non atteint (spécificité G − V +0,095 [0,054 ; 0,135], seuil +0,10) ; critère 2 non atteint (AUROC G − K1 −0,048 [−0,053 ; −0,043]) ; condition d'usage remplie (sensibilité de G au seuil EyePACS 0,925, borne basse 0,917). Conséquence du plan : V reste servi ; sur cette base, le modèle classique K1 fait mieux que les deux modèles de fondation. Gain valable pour MMRDR seulement.
- Étape 1 de G, résultat (23 déc., exploratoire : bases déjà lues, publié tel quel, `results/green_etape1.json`) : gain moyen d'AUROC G − V de +0,035, la règle de +0,02 est remplie et l'étape 2 est faite ; G dépasse V sur les cinq bases (Messidor-2 0,844 contre 0,752, Jichi 0,838 contre 0,802) mais reste sous K1 en moyenne (−0,025 d'AUROC) ; fausses alertes à sensibilité 0,90 réduites sur Messidor-2 (33,7 contre 43,5 pour 100) et IDRiD, pas sur Jichi ni FDR26. G : taux 1e-5, époque 9, AUROC 0,856 sur la validation EyePACS (V 0,771).
- Étape 2 de G sur MMRDR (23 déc., ajout daté au plan `docs/plans/adaptation_green.md`, commitée avant le calcul) : `scripts/green_etape2.py` évalue V, K1 et G une seule fois sur les 11 118 photos couleur de MMRDR, par image (pas d'identifiant patient), « toute rétinopathie » = stade 1 à 4 ; doublons exacts des bases déjà utilisées retirés et comptés ; critère 1 (spécificité à sensibilité 0,90, G − V ≥ +0,10, borne basse > 0), critère 2 (AUROC G − K1, borne basse > 0), condition d'usage (sensibilité au seuil EyePACS de G, borne basse ≥ 0,80), bootstrap apparié (1 000 tirages, graine 42) ; ne tourne que si la règle de l'étape 1 est remplie avec le même G ; totaux seulement ; tests sur données fictives.
- Étape 1 de G (23 déc., plan `docs/plans/adaptation_green.md`, commité avant le calcul) : `scripts/green_etape1.py` mesure V, K1 et G par image sur Messidor-2, DeepDRiD, IDRiD, FDR26 et la moitié « test » de Jichi (AUROC, fausses alertes à sensibilité 0,90), règle du gain moyen G − V ≥ +0,02, écart G − K1 publié sans règle ; G figé par l'empreinte de son fichier, V et K1 contrôlés sur leurs scores publiés, passage unique ; tests sur données fictives.
- Plan d'adaptation de RETFound-Green, ajout daté (23 déc., avant toute lecture de MMRDR) : la preuve de l'étape 2 se fait sur MMRDR (figshare 29423747, 11 118 photos couleur à 5 stades, jamais utilisée, absente du pré-entraînement de RETFound-Green) à la place de BRSET, avec les mêmes critères ; photos couleur seulement, « toute rétinopathie », par patient si un identifiant existe, doublons avec les bases déjà utilisées retirés ; ligne datée au plan BRSET.
- Évaluation de la valeur ajoutée de la tête peau (23 déc., plan `docs/plans/valeur_ajoutee_peau.md`) : `scripts/valeur_ajoutee_peau.py`, en deux étapes (`figer` : empreinte de KP1 et scores de validation redonnés sur le PC, sans lire DERM12345 ; `rapport` : passage unique), et tests sur données synthétiques ; commité avant toute évaluation de KP1 ou KP3 sur DERM12345.
- RETFound-Green adapté, G (23 déc., plan `docs/plans/adaptation_green.md`) : script `scripts/green_adapte.py` (recette de K1, sortie initialisée par la tête servie, trois taux choisis sur la validation EyePACS, coupe vérifiée par empreinte), tests (avant apprentissage, G redonne les scores servis) et notebook `notebooks/kaggle_green_adapte.ipynb` ; rien de calculé.
- Modèle classique KP1 de la peau (23 déc., plan `docs/plans/valeur_ajoutee_peau.md`) : script `scripts/modele_classique_peau.py` (recette de K1, découpage de la tête servie vérifié par empreinte avant tout calcul), tests, et notebook `notebooks/kaggle_modele_classique_peau.ipynb` ; rien de calculé.
- Plan d'adaptation directe de RETFound-Green (23 déc., commité avant tout calcul, `docs/plans/adaptation_green.md`) : tous les poids appris avec la recette de K1, sortie initialisée par la tête servie, taux choisi sur la validation EyePACS ; étape 1 exploratoire sur les cinq bases déjà lues (gain moyen d'AUROC ≥ +0,02 sur V pour continuer) ; étape 2 sur BRSET seulement (spécificité à sensibilité 0,90 : G − V ≥ +0,10 ; AUROC G − K1 > 0), ajout daté au plan BRSET.
- Plan de la valeur ajoutée de la tête peau face à un modèle classique (23 déc., proposé, rien de calculé) : PanDerm figé (P) contre ConvNeXt-Tiny réentraîné sur les mêmes images ISIC 2019 (KP1, recette de K1) et DINOv2-B figé (KP3), mélanome sur DERM12345, IC par patient (`docs/plans/valeur_ajoutee_peau.md`).
- Piste B, résultat de l'étape 1 (22 déc., exploratoire, publié tel quel) : gain moyen d'AUROC de
  la tête non linéaire de +0,002 sur Messidor-2, DeepDRiD, IDRiD, FDR26 et Jichi, sous la règle de
  +0,02 ; pas d'étape 2, aucune tête sauvée, la tête servie ne change pas
  (`results/tete_riche.json`, `docs/plans/tete_riche.md`).
- Piste B pour réduire les fausses alertes (22 déc.) : plan d'une tête non linéaire sur
  RETFound-Green figé, apprise sur les mêmes images que la tête servie, réglée sur la seule validation
  EyePACS ; développement exploratoire sur les bases déjà lues, preuve sur BRSET seulement
  (spécificité à sensibilité 0,90 : au moins +0,10, borne basse > 0). Plan commité avant tout calcul
  (`docs/plans/tete_riche.md`, ajout daté au plan BRSET).
- Proposition pour réduire les fausses alertes du dépistage (22 déc., non figée, rien de calculé) :
  quatre pistes, évaluation prévue sur BRSET seulement, critère à valider
  (`docs/plans/fausses_alertes.md`).
- Calibration par centre : `scripts/recaler_site.py` apprend le recalage des probabilités du
  dépistage sur les patients annotés d'un site (au moins 50, 200 conseillés), et
  `predict.py --site-calibration` affiche la probabilité recalée (`site_probability`), décisions
  inchangées. Lié à la tête par l'empreinte de ses poids. Mesuré : ECE sous 0,05 sur DeepDRiD, IDRiD
  et Jichi, pas sur Messidor-2 (`src/pipeline/site_calibration.py`, `docs/guide/prediction.md`).
- Démo : décision par patient pour le dépistage. On indique l'œil de chaque image, puis la page
  applique la règle B de `predict.py --patient-eyes` (moyenne de chaque œil, maximum des deux,
  seuil par patient), avec les mêmes avertissements (`demo.py`, route `/patient`).
- Démo : `demo.py --site-calibration` affiche la probabilité recalée sur le site pour le dépistage,
  décision inchangée ; fichier vérifié au démarrage contre la tête du dépistage.

### Modifié
- Page publique (30 déc.) : métadonnées à la version 1.7.0rc1 (`CITATION.cff`, description du paquet) ;
  README sans badge Colab vers l'ancienne ligne de base, schéma avec K1, glaucome noté non distribué ;
  aide de `predict.py`, docstrings et documents sans notes de suivi interne ; usage prévu de la carte
  du modèle aligné sur le pilote rétrospectif.
- Note de valeur commerciale : temps de calcul mesuré sur le PC (24 déc., processeur seul) : K1 0,084 s par image, dépistage servi 0,118 s, préparation 0,07 s ; résultats de la peau ajoutés à la réponse aux demandes du 23 décembre.
- Résultats du 23-24 déc. reportés (README, `docs/RESULTATS.md`, carte du modèle, note J90, feuille de route) : RETFound-Green adapté sous les critères sur MMRDR ; K1, à seuil fixé d'avance, réduit les fausses alertes sur MMRDR, Jichi et SUSTech-SYSU ; le servir est la suite proposée, après accord ; données indépendantes cochées (MMRDR, SUSTech-SYSU).
- Licence du code (23 déc.) : CC BY-NC 4.0 remplacée par tous droits réservés au nom de Marc Su, en vue d'une commercialisation (`LICENSE`, `README.md`, `CITATION.cff`, `pyproject.toml`, `THIRD_PARTY_NOTICES.md`) ; les deux fichiers adaptés de RETFound et les modèles et données de tiers gardent leurs propres conditions.
- Droits des tiers (23 déc.) : usage commercial accordé par les auteurs et les organismes de tous les modèles et jeux de données (licences non commerciales, règlements APTOS et EyePACS, accords Stanford AIMI, PhysioNet et Messidor-2 compris) ; mentions « non commercial » retirées des docs et des en-têtes de code, licences d'origine gardées pour mémoire. Citations et interdiction de redistribuer les données inchangées ; plans et entrées passées inchangés.
- Glossaire : statuts de preuve (développement, test interne, externe exposé ou indépendant, adaptation locale, exploratoire) et recalage par site.
- Contexte : source et unité des chiffres d'EyeArt précisées (AAO, et étude publiée par œil) ; `docs/USE_CASES.md` marqué comme document historique du 3 novembre.
- Démo : les contrôles communs aux deux requêtes POST (même machine, taille annoncée, plafond) sont regroupés dans une seule méthode ; réponses et messages inchangés.
- `scripts/recaler_site.py` refuse une image présente deux fois dans l'export de `predict.py` (elle compterait double) ; le guide conseille l'appariement par `image_sha256`.
- Démo : le choix de l'œil revient à « non précisé » après chaque image, pour ne pas enregistrer deux images du même œil par oubli ; crédit et licence de l'image IDRiD sous la capture du README.
- Dossier de pilote : note datée qui signale la seconde proposition de pilote (dépistage recalé par site, note J90) ; le choix reste à faire.
- Feuille de route : état au 23 décembre, avec les priorités du 17 décembre (valeur ajoutée, calibration, fausses alertes, données indépendantes).
- Carte du modèle : limites complétées (pas de supériorité face au modèle classique sur Jichi, recalage par site, piste B arrêtée).
- Piste B (tête plus riche) : arrêt et résultat reportés dans le README, `docs/RESULTATS.md` et la note J90 ; le README cite aussi l'étude indépendante d'IDx-DR (spécificité 0,689).
- Code servi : `predict.py` et la démo passent par un même module (`src/pipeline/serving.py`) pour la prédiction et ses contrôles, les cartes et le recalage sur un site ; la démo n'importe plus `predict.py`. Sorties identiques, vérifiées sur des images réelles (dépistage, peau, démo, cartes).
- Index de la documentation (`docs/README.md`), affiché par GitHub à l'ouverture du dossier `docs/`.
- Démo : page réorganisée en trois étapes (usage, image, cartes), décision du modèle mise en avant, avertissements inchangés ; capture d'écran dans le README (`docs/images/demo.png`).
- README ramené à une page (usages et chiffres clés, face à l'existant, essayer, limites) ; le détail des résultats, sans changement de texte, passe dans `docs/RESULTATS.md`, liens mis à jour.

## [1.6.0] — 2026-12-21

### Ajouté
- Repères face aux systèmes commerciaux (exploratoire, 18 déc.) : sur leur critère, rétinopathie à
  adresser par patient, sensibilité du dépistage servi de 0,94 à 0,98 (règle B ; 0,79 au Maroc),
  mais spécificité de 0,43 à 0,62, contre 0,85 à 0,91 publiées pour IDx-DR, EyeArt et Medios dans
  d'autres populations. Pas de valeur ajoutée en précision à ce seuil
  (`docs/plans/comparaison_existant.md`, `results/comparaison_existant.json`).
- Dépistage sur Jichi (Japon, 2 740 patients diabétiques), plan et script commités avant la lecture des
  stades, passage unique du 17 déc. : sensibilité 0,758 [0,735 ; 0,780] au seuil servi, **critère non
  atteint** ; un seuil local ne réduit pas les fausses alertes, **critère non atteint** ; recalage des
  probabilités, ECE 0,103 → 0,032, critère atteint. Seuil servi inchangé (`docs/plans/jichi.md`,
  `results/jichi.json`).
- Comparaison à un modèle classique et à un modèle généraliste sur Jichi : plan commité avant la
  lecture des stades, entraînement du modèle classique (`scripts/modele_classique.py`, notebook Kaggle)
  et script de comparaison à passage unique (`scripts/valeur_ajoutee.py`, `docs/plans/valeur_ajoutee.md`).
  **Résultat du passage unique (20 déc.) : pas de supériorité.** Sur 1 370 patients de Jichi, AUROC
  0,803 pour le dépistage servi, contre 0,906 pour le modèle classique réentraîné, 0,905 à 0,922 une
  fois adapté avec 50 à tous les patients du centre, et 0,810 pour DINOv2-B figé. Écart à la référence
  (100 patients) : −0,108 [−0,131 ; −0,087]. À sensibilité 0,90 : 37,9 fausses alertes pour 100
  examens, contre 22,2 pour le modèle classique (`results/valeur_ajoutee.json`).
- Dépistage sur BRSET (Brésil) : plan, script à passage unique et tests, écrits avant tout accès aux
  données (`docs/plans/brset.md`, `scripts/brset.py`). Aucun résultat à ce jour.
- Correction : IDRiD, base externe, compte 473 images après retrait de 43 images communes avec
  l'entraînement RFMiD (même ville que RFMiD). Sans ces images :
  sensibilité du dépistage 0,952 [0,928 ; 0,975] (0,957 avant), conclusions inchangées. Aucun
  doublon de ce type sur Messidor-2, DeepDRiD et FDR26
  (`scripts/doublons_confirmations_retine.py`, `results/doublons_confirmations_retine.json`).
- Tête de dépistage apprise sur plusieurs sites (exploratoire, passage unique du 16 déc.) : chaque
  site laissé de côté à son tour, **critères non atteints**. Gain moyen d'AUROC −0,003
  [−0,010 ; +0,003] ; mieux sur Messidor-2 (+0,029), moins bien sur DeepDRiD (−0,018) et FDR26
  (−0,033). La tête servie reste en place (`docs/plans/depistage_multi_sites.md`,
  `results/depistage_multi_sites.json`).
- Adaptation du seuil du dépistage à un site, mesurée sur FDR26 (plan validé et passage unique
  le 7 déc.) : seuil recalé sur la moitié des patients, sensibilité 0,874 [0,853 ; 0,895] sur
  l'autre moitié (0,621 au seuil servi), spécificité 0,37 ; 100 patients annotés suffisent dans
  99 % des tirages (`results/adaptation_fdr26.json`, `docs/ADAPTATION_SITE.md`). Seuil servi inchangé.

- `predict.py --glaucoma` : 3e indication branchée sur le socle par le registre des têtes
  (démonstration locale). La tête glaucome du 27 nov. (RETFound, AIROGS) est recopiée telle
  quelle au format servi par `scripts/save_glaucoma_head.py` et reste hors du dépôt (clause
  « pas de modification » d'AIROGS) ; sans elle, l'option s'arrête avec un message clair.
  Score de la mesure redonné sur 20 images d'ODIR (écart 1,2×10⁻⁵). Seuil gelé, non
  transposable à PAPILA (avertissement affiché).
- Glaucome sur un second site, HYGD (Israël, 747 images, 288 patients ; passage unique du 8 déc.) :
  AUROC 0,764 [0,711 ; 0,813], **critère non atteint**. Seuil adapté au site : sensibilité
  0,898 [0,868 ; 0,928], spécificité 0,36 (`results/glaucome_hygd.json`).
- Adaptation du seuil du glaucome sur PAPILA (passage unique du 8 déc.) : sensibilité
  0,874 [0,802 ; 0,941] contre 0,287 au seuil gelé, critère atteint de justesse, spécificité 0,44
  (`results/adaptation_papila.json`). Seuil servi inchangé.
- Tête glaucome v2 apprise sur quatre bases (AIROGS, ODIR, PAPILA, HYGD), testée une seule fois sur
  Chákṣu (Inde, 1 345 images, 8 déc.) : AUROC 0,650 [0,612 ; 0,695], **palier 0,75 non atteint**,
  gain sur la v1 +0,001 [−0,023 ; +0,026]. La v1 reste en place
  (`results/glaucome_v2_selection.json`, `results/glaucome_v2_chaksu.json`).
- Seconde carte de `--explain` sur images sans rétinopathie (Messidor-2, 1 744 images ; analyse
  courte, plan et script commités avant calcul, passage unique du 9 déc.) : score « 5 % en cyan »,
  grade ≥ 2 contre grade 0, AUROC 0,813 [0,784 ; 0,839], **critère ≥ 0,80 non atteint** ; aucune
  séparation pour le grade 1 ; une image saine sur deux a au moins une case ≥ 0,5. La carte
  localise, elle ne détecte pas ; `predict.py` inchangé (`results/carte_lesions_saines.json`).
- Carte de lésions v2, apprise aussi sur 134 rétines saines d'IDRiD (plan validé, variante figée
  avant test, passage unique du 9 déc.) : détection sur DeepDRiD, grade ≥ 2 contre 0, AUROC
  0,894 [0,874 ; 0,912], **critère atteint** ; localisation sur TJDR, écart v2 − v1 −0,014
  [−0,023 ; −0,005], **non-régression non atteinte** (borne < −0,02). La v2 n'est pas servie ;
  `predict.py` inchangé (`results/carte_lesions_v2_test.json`). Le descriptif « plancher + tête »
  de ce fichier est faux (décision de la tête lue comme toujours positive) ; correction à part.
- Correction de ce descriptif (10 déc., plan et script commités avant calcul) : avec
  l'affichage servi, 25,6 % des images saines de DeepDRiD ont au moins une case colorée, contre
  90,2 % des rétinopathies modérées ou plus (`results/carte_lesions_v2_correction.json`).
- Carte de lésions v1 ou v2, confirmation sur FDR26 (plan validé, script commité avant calcul,
  passage unique du 11 déc.) : écart apparié d'AUROC v2 − v1 +0,019 [+0,009 ; +0,028], **gain
  confirmé, la v2 reste servie** ; v2 0,870 [0,854 ; 0,887]. Stades légers non distingués
  (0,507) ; aucune case colorée sur 31 % des rétinopathies modérées ou plus
  (`results/carte_lesions_v1_v2_fdr26.json`).
- Démo locale (`demo.py`) : glaucome proposé quand ses fichiers locaux sont sur le poste, et cartes
  sur demande (zones suspectes de la rétine, occlusion).
- `predict.py --explain` prévient quand la carte des lésions ne colore rien : une planche sans
  couleur ne veut pas dire que l'œil est sain.

### Modifié
- Dépistage (`--dr-screening`, démo) : avertissement affiché avec chaque résultat, sur les fausses
  alertes (environ une image sans rétinopathie sur deux), le seuil qui ne se transpose pas à tous les
  sites et le modèle classique qui classe mieux sur Jichi (`src/pipeline/registry.py`).
- `predict.py` : une tête peau chargée par `--head` exige `--dermoscopie`, comme `--skin`, et les
  avertissements de la peau et du glaucome suivent la tête chargée. Une image non lue n'arrête plus
  le lot (raison dans le JSON, code de sortie 1). Pas de carte `--explain` quand le routeur contredit
  l'usage choisi, comme dans la démo. Scores inchangés.
- `predict.py` et démo : images en niveaux de gris à plus de 8 bits refusées (elles étaient lues
  presque toutes blanches).
- Démo locale : image démesurée, taille invalide ou requête d'un autre site refusées avec un message
  clair ; aucune carte quand le routeur contredit l'usage choisi (le score reste donné, avec
  l'avertissement) ; champ image et résultat lisibles par un lecteur d'écran.
- `predict.py --glaucoma` : l'avertissement donne les quatre bases externes (critère atteint sur
  ODIR seulement).
- `predict.py --explain` sert la carte de lésions **v2** (`heads/lesions_green_cells_v2.pt`) :
  cases colorées au-dessus du plancher 0,4725, seulement si la tête de dépistage est positive
  (`floor`, `coloured_cells`, `shown` dans le JSON). Décision prise après lecture du test du
  9 déc. (non-régression TJDR manquée de 0,003), après accord ; la v1 reste dans
  `heads/` et garde l'affichage « 5 % en cyan » si on la recharge.
- README : localisation des zones suspectes marquée atteinte (seconde carte de `--explain`
  validée sur TJDR, IDRiD test et DDR), avec ses réserves.

### Corrigé
- Export Kaggle du modèle classique : les sorties K1 d'un lancement précédent sont mises de côté, le
  succès du script et la date de chaque fichier sont vérifiés avant l'archive ; si K1 échoue, l'archive
  est marquée partielle et ne contient que les représentations de K3. Dans un dépôt Git, une erreur de
  Git refuse désormais le dossier de sortie au lieu de valoir « hors dépôt ».
- Modèle classique (`scripts/modele_classique.py`) : graine fixée avant la construction du réseau et
  dernier lot incomplet gardé à chaque époque (variante « v2 », enregistrée avec K1). La comparaison du
  20 déc., faite avec l'ancienne variante, est close : ses étapes de calcul sont refusées.
- Export de `predict.py` : empreinte du checkpoint du routeur effectivement lu et état de son
  contrôle (`router_checkpoint_sha256`, `router_checkpoint_check`) ; guide de prédiction séparant le
  format actuel (v3) de la lecture des anciens exports (v2). Les « audits indépendants » de novembre
  deviennent « audits » : ils ont été faits par l'auteur du projet.
- Décision par patient (`--patient-eyes`) : suspendue si une image de l'œil qui décide est signalée
  par le contrôle du type d'image ; yeux exploitables, images signalées et œil décisif dans le JSON.
  Texte de la règle B corrigé (0,917 est une estimation sur DeepDRiD, pas une borne basse).
- Export de `predict.py` (schéma `predictions-v3`) : `head_file_sha256` donne l'empreinte du
  fichier de la tête, `head_sha256` celle de ses poids, la même que dans les seuils. En v2,
  `head_sha256` désignait l'empreinte du fichier.
- Comparaison sur Jichi : fichiers de scores écrits d'un bloc, avec le réglage, la graine et
  l'effectif de K2, relus avant de réserver le passage unique (aucun score calculé à ce jour).
  Variante d'apprentissage de K1 et K2 consignée dans un ajout daté au plan et dans le rapport.
- Modèle classique : sortie refusée dans un dossier déjà utilisé ou suivi par Git, archive Kaggle
  limitée aux fichiers attendus, contrôle des données restreintes étendu à tous les NPZ suivis.
- BRSET, avant tout accès aux données : masquage d'une deuxième case quand une seule case de moins
  de 10 pourrait se déduire du total ; annotation manquante comptée comme inconnue, et non comme
  « sans défaut » ; tirages exclus et positifs par tirage publiés (ajout daté au plan).
- Résumé du dépistage : IDRiD à 95 % sur 473 images, spécificité par image de 0,41 à 0,49, et
  trois bases externes sur cinq au seuil servi dans la note J90.

## [1.5.0] — 2026-12-07

### Ajouté
- Validation externe des cartes de `predict.py --explain` sur DDR (757 images, plan validé le
  3 déc., passage unique le 4 déc.) : Green, écart à la position +0,123 [+0,111 ; +0,136],
  critère atteint, mesure non aveugle ; README, docstring de `predict.py`, guide et feuille de
  route mis à jour (`results/occlusion_externe.json`).
- Seconde planche de `predict.py --explain` (RETFound-Green, fond d'œil) : lésions de
  rétinopathie probables, segmentation par case apprise sur IDRiD
  (`heads/lesions_green_cells.pt`, `scripts/build_lesion_model.py`). Plan validé le 4 déc.,
  passage unique : AUROC au pixel 0,859 (IDRiD test) et 0,855 (DDR) contre 0,657 et 0,673
  pour l'occlusion (`results/cartes_explain.json`) ; sur TJDR, base aveugle d'un autre
  centre, 0,835 contre 0,741, écart +0,093 [+0,044 ; +0,138] (`results/cartes_explain_tjdr.json`).
- Chaque prédiction (JSON, `predict.py`, démo) porte un `status` : refus pour qualité
  insuffisante, type d'image non pris en charge selon le routeur, à revoir, scores sans
  décision, analysée. Un refus ou une absence de décision n'est jamais présenté comme un
  négatif. Champs ajoutés sans changer le schéma `predictions-v2`.
- Validation externe du dépistage sur FDR26 (Maroc, 2 999 images, 1 918 patients ; plan validé
  et passage unique le 7 déc.) : sensibilité 0,621 [0,598 ; 0,644], critère (≥ 0,80) non
  atteint, seuil inchangé ; Green − RETFound +0,073 [+0,046 ; +0,101], Green confirmé sur
  trois bases indépendantes sur quatre (`results/confirmation_fdr26.json`).
- Chiffres du dépistage pour 100 examens (alertes, cas ratés, décision par patient) sur
  Messidor-2 et DeepDRiD, tirés des résultats publiés (README, fiche partenaires).

### Modifié
- Suite de l'audit du 7 décembre : le score est présenté comme « score du modèle, non
  calibré sur ce site » et non comme une probabilité individuelle (démo, `predict.py`,
  `score_note` dans le JSON) ; chaque résultat du README et de la fiche partenaires porte un
  statut de preuve (développement, test interne, externe exposé, externe indépendant) ;
  DDR est partout présenté comme *externe exposé* pour Green ; RFMiD : 27 maladies scorées
  sur 28 ; le README distingue ce qui marche sans poids de ce qui demande les poids des
  modèles figés, et le guide d'installation ce que `predict.py` charge réellement.

## [1.4.0] — 2026-12-03

### Corrigé
- Audit du 1er déc. : le plan photos cliniques ne relie plus l'absence d'écart démontré sur
  DDI à la faible performance générale ; les deux observations sont données côte à côte. Les
  rapports des futurs passages enregistrent les empreintes de leurs entrées (tête, checkpoint,
  table, représentations ; `src/eval/provenance.py`), et le script glaucome refuse de réutiliser
  les indices de l'étape « doublons » si ses entrées ont changé. Résultats archivés inchangés.
  Plus d'avertissement PyTorch sur les représentations en lecture seule (`fit_head`, mêmes
  valeurs).
- Audit du 30 nov. : la fiche partenaire sépare découpage, intervalles de confiance et
  indépendance vis-à-vis du pré-entraînement, présente PAPILA comme une autre cohorte (appareil,
  population, définition) et donne le résultat sur photos de smartphone ; la relecture du
  dermatologue est présentée avec ses deux dénominateurs (9 mélanomes sur 10, 5 autres lésions
  sur 10) comme une relecture exploratoire ; feuille de route à jour pour PanDerm sur
  PAD-UFES-20. Plan photos cliniques : choix de calcul consignés, absence d'identifiant patient
  dans DDI déclarée (substitution à valider) ; chargeur DDI adapté au CSV livré
  (`malignancy(malig=1)`, sous-dossier `images/`).

### Ajouté
- Validation externe des cartes de `predict.py --explain` (plan
  `docs/plans/occlusion_externe.md`, validé le 3 déc.) : script `scripts/occlusion_externe.py`
  et test écrits avant le calcul ; cartes calculées par le code de `--explain` sur les
  757 images de DDR (Green sur le PC, RETFound sur GPU Kaggle :
  `notebooks/kaggle_occlusion_retfound.ipynb`), analyse en passage unique.
- Fiche partenaires en anglais (`docs/PARTNERS.md`) : section sur la peau limitée à la
  dermoscopie (déclaration obligatoire, seuil figé, ce qu'un partenaire fournirait) et
  résultat de la localisation sur DDR.
- `predict.py --skin` exige `--dermoscopie` (plan `docs/plans/declaration_dermoscopie.md`,
  validé le 2 déc.) : sans cette déclaration, la prédiction est refusée avec un message ; la
  démo demande de cocher « dermatoscope ». **Changement incompatible** : ajouter
  `--dermoscopie` aux appels de `--skin`. Tête, seuil et scores inchangés.
- Routeur sur photos de peau (plan `docs/plans/routeur_photos_peau.md`, passage unique du
  2 déc.) : critère non atteint, comme attendu après SLICE-3D ; le routeur envoie à la
  dermoscopie 99,3 % des photos PAD-UFES-20, 99,6 % des photos cliniques MILK10k et 86,9 %
  de DDI (contrôle ISIC : rappel 0,996). Il reconnaît la peau, pas le dermatoscope.
- Périmètre peau décidé le 2 déc. (`docs/plans/perimetre_peau.md`) :
  dermoscopie seulement ; seuil de la tête de dermoscopie figé (0,0612, choisi le 13 nov. sur
  la validation ISIC 2019), modifiable seulement par un plan avec les données d'un site.
- Localisation externe sur DDR (plan `docs/plans/localisation_externe.md`, passage unique du
  2 déc.) : la segmentation par case apprise sur IDRiD, sans réapprentissage, atteint son
  critère sur 757 images d'un second centre (exsudats durs, Green : AP 0,447 contre 0,027
  pour la position, écart +0,421 [+0,396 ; +0,444]) ; RETFound, aveugle à DDR, dépasse aussi
  la position (+0,136). Porte sur la segmentation, pas sur les cartes d'occlusion de
  `--explain` (README mis à jour).
- Recalage isotonique sur IDRiD (plan `docs/plans/recalibration_isotonique.md`, passage unique
  du 2 déc.) : ECE 0,148 → 0,046, critère atteint ; Platt fait aussi bien (0,046) sans changer
  de décision (l'isotonique en change 20 sur 362). Recalage des probabilités ajouté comme
  option à confirmer dans `docs/ADAPTATION_SITE.md`.
- Tête photo multi-sources (plan `docs/plans/tete_photo_multisources.md`, accord le
  1er déc., passage unique) : une source laissée de côté sur PAD-UFES-20, MILK10k (5 240
  photos cliniques, utilisées pour la première fois) et DDI. AUROC 0,734 sur PAD-UFES-20,
  0,731 sur MILK10k, 0,608 sur DDI : critère (≥ 0,70 sur les trois) non atteint, seuil non
  transposable d'une source à l'autre.
- Tête photo (plan `docs/plans/tete_photo.md` validé le 1er déc., passage unique) : apprise
  sur PAD-UFES-20 (test interne 0,885), elle se transpose mal aux photos cliniques de DDI
  (AUROC 0,641 [0,593 ; 0,691] ; écart avec la tête P +0,058 [−0,002 ; +0,120] ; sensibilité
  0,23 au seuil choisi au Brésil). Critère non atteint ; tête gardée en local.
- Recalage des probabilités par site (plan `docs/plans/recalibration_site.md` validé le
  1er déc., passage unique) : ECE 0,119 → 0,028 sur DeepDRiD, 0,127 → 0,075 sur Messidor-2.
  Critère (≤ 0,05 sur les deux bases) non atteint ; le score n'est toujours pas une
  probabilité hors site.
- Doublons entre bases de test et ISIC 2019 (contrôle demandé le 1er déc.) : aucun
  fichier identique ni quasi-doublon (cosinus ≥ 0,999) entre DDI (656 images) ou PAD-UFES-20
  (2 298) et les 31 522 images d'ISIC 2019. `scripts/doublons_inter_bases.py`,
  `results/doublons_inter_bases.json`, section dans `docs/DERMATOLOGIE.md`.
- Photos de smartphone (plan `docs/plans/photos_cliniques.md` validé le 30 nov., passage unique
  du 30 nov.) : sur PAD-UFES-20, la tête peau PanDerm repère mal les cancers (AUROC 0,594
  [0,567 ; 0,622], contre 0,924 pour une tête apprise sur place ; écart −0,330
  [−0,357 ; −0,301]), critère non atteint. Usage maintenu à la dermoscopie, limite d'usage
  chiffrée. `scripts/photos_cliniques.py`, `results/photos_cliniques_pad.json`.
- Peau très foncée (même plan, passage unique du 30 nov. au soir, DDI de Stanford AIMI,
  656 photos cliniques) : AUROC malin contre bénin 0,570 [0,471 ; 0,665] en phototypes V-VI
  (207 images, 48 malignes) contre 0,543 [0,458 ; 0,636] en I-II ; écart +0,028
  [−0,110 ; +0,162], sans écart démontré. Sur ces photos cliniques, la tête est proche du
  hasard dans tous les groupes (0,583) : la dermoscopie sur peau très foncée reste non évaluée.
  Limite d'usage réécrite. `results/photos_cliniques_ddi.json` (totaux par groupe seulement).

### Documentation
- `docs/plans/photos_cliniques.md` : plan proposé le 30 nov., à valider avant tout
  calcul. PanDerm sur photos de smartphone (PAD-UFES-20, critère fixé) et sur peau très foncée
  (DDI, Fitzpatrick V-VI, accès à demander). SCIN et Fitzpatrick17k écartées. Rien n'est calculé.
- Documents pour les partenaires et les non-spécialistes, sans chiffre nouveau sur les modèles :
  fiche partenaire en anglais (`docs/PARTNERS.md`), adaptation à un nouveau site avec les temps
  de calcul mesurés le 30 nov. sur le PC du projet (`docs/ADAPTATION_SITE.md`), contexte,
  produits existants, cadre réglementaire et positionnement avec sources datées
  (`docs/CONTEXTE.md`), glossaire (`docs/GLOSSAIRE.md`).

### Modifié
- Peau, d'après la relecture du dermatologue (30 nov.) : le message de la zone « à revoir »
  devient « Relecture nécessaire : le score de mélanome est proche du seuil utilisé pour le
  signaler. » (le chiffre de 6 % passe dans la documentation, avec son dénominateur : 336
  lésions sur 5 240) ; la limite d'usage donne le type d'image validé (dermoscopie), l'AUROC
  de chaque groupe et du reste, l'effectif, l'IC, la nature de l'échelle de teint, et
  distingue « non évaluée » de « moins bien classé ». Modèle et seuil inchangés.

### Ajouté
- Relecture dermatologue (20 cas MILK10k en aveugle, lecture du 30 nov.) : Q1 « non » pour
  les 20 cas (aucune différence entre la zone « à revoir » et le reste) ; Q2 « envisager un
  mélanome » pour 9 mélanomes sur 10 et 5 autres lésions sur 10. Remarques sur le message près
  du seuil et la limite d'usage, à intégrer. `scripts/skin_review_results.py`,
  `results/skin_review.json`, `results/skin_review_judgments.csv` ; fichier reçu dans `prive/`.

## [1.3.0] — 2026-11-30

### Modifié
- Checkout propre et CI : sans le détecteur qualité local (`results/quality_deepdrid_detector.npz`,
  non versionné car il contient des scores par image), `--quality-warning` s'arrête avec un message
  explicite et le test d'empreinte du fichier local est sauté ; l'empreinte attendue reste
  vérifiée contre `results/quality_ddr_validation.json`. Procédure dans `docs/guide/prediction.md`.
- Détecteur qualité des fonds d'œil : une seule implémentation (`QualityDetector` dans
  `src/pipeline/quality_warning.py`), utilisée par `predict.py --quality-warning` et par les
  scripts de validation DDR, avec le même seuil, le même checkpoint et la même préparation
  (vérifié par un test). Résultats inchangés : 66,6 % des non gradables DDR signalées, comme
  dans `results/quality_ddr_validation.json`.
- `docs/GUIDE.md` devient un sommaire ; le contenu, inchangé, est réparti en cinq pages
  dans `docs/guide/` (installation, données, entraînement, validations, prédiction). Liens
  du README et de `predict.py` mis à jour.

### Ajouté
- Tête glaucome (plan validé le 27 nov., passage unique du 27 nov.) : apprise sur AIROGS
  Lite, aucune image de confirmation liée par un quasi-doublon. ODIR (principale) : AUROC
  0,849 [0,818 ; 0,880], critère atteint. PAPILA (secondaire) : 0,828 [0,770 ; 0,886], non
  atteint ; au seuil d'AIROGS, sensibilité 0,29 sur PAPILA. `results/glaucoma_head.json`,
  `results/glaucoma_duplicates.json` ; tête gardée en local, rien n'est servi.
- Plan glaucome, prérequis vérifiés le 27 nov. avant tout calcul : provenance d'AIROGS Lite
  (md5 identiques à Zenodo), licence CC BY-NC-ND 4.0 notée dans `docs/DROITS_DONNEES.md`,
  pré-entraînement de RETFound sans ODIR ni PAPILA ; licence PAPILA encore à lire. Deux
  précisions validées le 27 nov. (yeux suspects exclus de l'analyse principale,
  tête gardée hors du dépôt).
  `src/data/airogs_dataset.py` (une image = un groupe) et son test ; `airogs` ajouté à
  `scripts/extract_embeddings.py`.
- `scripts/glaucoma_head.py` (plan glaucome) et son test sur données synthétiques : étape
  « doublons » (cosinus >= 0,999, dans AIROGS et entre AIROGS et ODIR, sans score), puis étape
  « calcul », qui exige la première ; tête gardée hors du dépôt. Rien n'est calculé.
- PAPILA (confirmation secondaire du plan glaucome) : licence CC BY 4.0 lue sur figshare le
  27 nov., notée dans `docs/DROITS_DONNEES.md` ; `src/data/papila_dataset.py` (diagnostic par
  œil, effectifs identiques au tableau 4 de l'article) et son test ; PAPILA ajoutée à
  `scripts/extract_embeddings.py` et aux deux étapes de `scripts/glaucoma_head.py`.
- `requirements-lock.txt` : versions exactes de l'environnement validé (Windows 11,
  Python 3.12.10, CPU) ; `requirements.txt` garde les bornes pour Kaggle et Colab.
- `results/README.md` : index des fichiers de `results/` et `heads/` (servi, actuel,
  historique), sans déplacement ni suppression.
- Registre des têtes servies (`src/pipeline/registry.py`) : `predict.py` y lit les
  préréglages de `--dr-screening` et `--skin` (inchangés) ; `tests/test_registry.py` vérifie
  chaque tête et le lien de ses seuils. Guide `docs/MODULARITE.md` (ajouter une tête ou une
  modalité).
- Démo locale dans le navigateur (`demo.py`, commande `vh-demo`) : dépistage RD ou peau,
  même calcul que `predict.py`, écoute sur 127.0.0.1 seulement, image temporaire supprimée.
- `docs/DEFINITIONS_ETIQUETTES.md` : définitions des étiquettes selon les bases (stades,
  non gradable, unité image/œil/patient, confirmation histologique) ; les points non
  documentés sont marqués « à vérifier ».
- `docs/plans/depistage_par_patient.md` : plan du dépistage par patient (deux yeux), proposé
  et validé le 25 nov., avant tout calcul.
- `docs/plans/references_simples.md` : plan des références simples (DINOv2-B généraliste
  contre Green sur RFMiD et ODIR ; profil du patient seul contre la tête peau sur ISIC 2019),
  proposé et validé le 25 nov., avant tout calcul.
- `scripts/dr_screening_patient.py` : dépistage par patient selon le plan validé (passage
  unique du 25 nov.). Critères atteints sur DeepDRiD : spécificité 0,577 contre 0,239 pour la
  règle actuelle agrégée par patient (écart +0,337 [+0,265 ; +0,411]), sensibilité 0,917
  [0,886 ; 0,944]. Sur Messidor-2, même sens, mais la borne basse de la sensibilité est de
  0,779. Rien n'est branché dans `predict.py` avant la décision.
- `scripts/baseline_skin_profile.py` : référence « profil du patient seul » (âge, sexe, site)
  contre la tête peau servie, test ISIC 2019 : 0,692 contre 0,918, écart +0,226
  [+0,209 ; +0,240], critère atteint. Le profil seul prédit presque aussi bien la kératose
  actinique. DERM12345 non mesuré (pas de métadonnées de profil).
- `scripts/baseline_generalist_retina.py` : référence « généraliste » en rétine, test RFMiD :
  Green 0,871 contre DINOv2-B 0,863, écart +0,008 [−0,015 ; +0,035], **critère non atteint**,
  l'apport du modèle spécialisé n'est pas démontré par ce test. Confirmation ODIR avec RETFound
  au lieu de Green (écart au plan, signalé). `extract_embeddings.py` accepte ODIR.
- `predict.py --patient-eyes G D ...` (avec `--dr-screening`, désactivé par défaut,
  accordé le 26 nov.) : décision par patient à partir des deux yeux, règle B
  du plan (moyenne par œil, maximum des yeux, seuil 0,178 choisi par patient sur EyePACS),
  liée à la tête et aux seuils servis. La décision par image reste affichée ; la borne basse
  de sensibilité sur Messidor-2 (0,779) est rappelée. Ajoutée sous `patient_decision` dans
  `--out`. Vérifiée sur un patient DeepDRiD réel contre le score archivé.
- `docs/TROISIEME_INDICATION.md` : brouillon de la note J90 pour arbitrer la 3e indication
  (critères validés le 26 nov. : accès aux données, modèle figé adapté,
  validation externe). Collaborations (Fabry, TSA) en attente ; plan glaucome proposé le 26 nov.
  (`docs/plans/glaucome.md`), validé tel quel le 27 nov. (rien de calculé).
- `scripts/socle_check.py` : contrôle de bout en bout du socle (plan
  `docs/plans/socle_modulaire.md`, validé le 26 nov., passage unique) : `predict.py` redonne
  les scores archivés sur 20 images de Messidor-2 (`--dr-screening`, écart ≤ 6×10⁻⁷) et 20 de
  MILK10k (`--skin`, 8 classes, écart ≤ 1,6×10⁻⁶), sans décision changée. Point J90 « socle
  modulaire » coché ; note dans `docs/MODULARITE.md`.
- `scripts/skin_review_sample.py` et `docs/plans/relecture_dermatologue.md` : échantillon en
  aveugle de 20 lésions MILK10k (10 dans la zone « à revoir », 10 hors zone, 5 mélanomes par
  groupe) pour la relecture
  par un dermatologue, accordée le 26 nov.
- `predict.py` : sur une console Windows classique (cp1252), un caractère non affichable
  (« ⚠ ») est remplacé au lieu d'arrêter l'affichage.
- Notebooks `kaggle_ddr_green224`, `kaggle_quality_ddr`, `kaggle_quality_ddr_extras` : clonage
  du dépôt privé avec le secret `GITHUB_TOKEN`, comme les autres notebooks.
- `predict.py --review-band` (avec `--skin`, désactivé par défaut) : avertissement « score
  proche du seuil, à revoir par un professionnel » pour le mélanome, largeur fixée par le
  plan du score de confiance (`src/pipeline/review_band.py`). Liée à la tête et au seuil qui
  l'ont produite ; refusée si le critère n'était pas atteint. Ne change pas la décision.
  Vérifiée sur deux images du test ISIC 2019 (une proche du seuil, une loin) contre les scores
  archivés.
- `scripts/confidence_band.py` : zone « à revoir » autour du seuil (plan
  `docs/plans/score_de_confiance.md`, validé le 26 nov., passage unique). Mélanome sur
  MILK10k, k = 10 % : sensibilité +0,027 [+0,012 ; +0,044], spécificité +0,020
  [+0,016 ; +0,025] hors bande, critère atteint. Rétinopathie : critère non atteint
  (spécificité sans gain sur DeepDRiD et Messidor-2). ECE hors site de la rétinopathie 0,11 à
  0,12, écrite dans les limites du README.
- `scripts/subgroup_performance.py` : performances par sous-groupe (plan validé le 26 nov.,
  passage unique). Tête peau servie : mélanome moins bien classé chez les 40 ans ou moins
  (ISIC 2019 −0,043 [−0,070 ; −0,017] ; MILK10k −0,136 [−0,221 ; −0,062]) et sur peau plus
  foncée (MILK10k, teint 0 à 2 : −0,103 [−0,149 ; −0,058]) ; peau très foncée non évaluée.
  Limite d'usage ajoutée au README et à `docs/DERMATOLOGIE.md` ; aucun modèle modifié.
- `predict.py --quality-warning` (fonds d'œil, désactivé par défaut) : avertissement
  « visibilité réduite, à vérifier » du détecteur DeepDRiD validé sur DDR, seuil 0,989 ; ne bloque
  jamais et ne change pas le résultat. Score et provenance du détecteur dans `--out`.
  Reproduction sur les 400 images de validation DeepDRiD : écart ≤ 1,3×10⁻⁵
  (`scripts/check_quality_warning.py`). Message révisé le 25 nov. après la relecture de
  60 planches DDR par un ophtalmologiste (`docs/QUALITE_EXPOSITION.md`).

### Corrigé
- Audit du 24 nov., constat 2 : la page de la démo est livrée avec le paquet
  (`src/pipeline/demo_page.html`, au lieu de `assets/demo.html`) ; têtes, seuils et poids
  sont lus sous `--root` (dossier courant par défaut) et la démo refuse de démarrer en
  listant les fichiers absents. Vérifié depuis une wheel installée hors du dépôt : page 200
  et prédiction identique avec les artefacts du dépôt.
- Constat 3 : la CI construit la wheel, l'installe dans un environnement neuf et teste la
  page servie ; le job Windows installe les versions figées (`requirements-lock.txt`).
- Audit du 23 nov., constat N2 : `verify_cache_sources.py` échoue si aucun cache
  n'a été contrôlé (dossier vide, filtre sans correspondance) et affiche un bilan de
  couverture.
- Constat N3 : `predict.py --out` écrit `{"schema", "provenance", "predictions"}` : tête,
  checkpoint et seuils avec leurs empreintes, politique, préparation, routeur et commit ;
  chaque prédiction porte l'empreinte de son image. **Format changé** : la liste des
  prédictions est sous `predictions`.
- Constat N4 : `quality_ddr_second_reading.py` écrit les métriques indéfinies en `null`
  (JSON strict, `allow_nan=False`) ; fonction commune `json_safe`.
- Constat N5 : le README ne dit plus que la tête PanDerm « ne se transpose pas » aux photos
  de téléphone : elle n'y a pas été mesurée ; la perte de 0,21 concerne l'ancienne tête
  DINOv2-B.

## [1.2.0] — 2026-11-23

### Ajouté
- Qualité DDR, compléments Kaggle (23 nov.) : le contrôle servi par `predict.py` repère 13 %
  des images non gradables avec 0,3 % de fausses alertes (VPP 0,82), le détecteur proposé
  67 % avec 17 % (AUROC +0,115 [+0,090 ; +0,140]) ; relecture de 24 planches sur 105
  (fausses alertes au stade 4 souvent avec un vrai défaut, une image manquée qui n'est pas
  un fond d'œil, cartes d'occlusion pour moitié hors de la rétine). `docs/QUALITE_EXPOSITION.md`.

### Corrigé
- Audit du 20 nov., constat F7 : README et aide de `predict.py` ne parlent plus
  d'« égalité » sur IDRiD (« pas de gain démontré ») ni de « personnes saines » (taux par
  image) ; la perte de 0,21 d'AUROC sur PAD-UFES-20 est attribuée à l'ancienne tête
  DINOv2-B, PanDerm n'ayant pas été mesurée sur cette base.
- Constat F1 : `panderm_snapshot.py` s'arrête avant toute écriture si une reproduction sort
  de la tolérance ; sinon archives et manifeste sont écrits à part puis remplacés ensemble,
  avec retour à la version précédente en cas d'erreur.
- Constat F2 : `predict.py --explain` nomme chaque planche avec l'image, son extension et une
  empreinte de son chemin ; deux images de même nom ne s'écrasent plus.
- Constat F3 : le contrat tête/seuils inclut la modalité et la transformation peau ; avant
  toute prédiction et avant les seuils, `Predictor` et `load_served_head` refusent une tête
  dont la modalité, le prétraitement ou la transformation ne correspondent pas au code. Les
  fichiers de seuils antérieurs (sans ces champs) restent acceptés après ce contrôle ;
  l'ancienne tête DINOv2-B, sans transformation enregistrée, donne un avertissement.
- Constat F5 : les analyses qualité chargent leurs caches avec `load_checked` (clés uniques,
  valeurs finies, provenance attendue par backbone), sans réécriture.
- Constat F6 : la planche d'occlusion colore au plus 5 % des pixels, même avec des ex aequo
  (départage stable) ; rien quand aucun effet n'est positif.
- Constats F8 à F10 : l'ECE et la courbe de fiabilité ne séparent plus les scores identiques
  (invariance à l'ordre ; écart ≤ 1,3×10⁻⁸ sur les archives, aucune mesure à recalculer) ;
  le recalibrage par température travaille en float64 (scores saturés finis) ; une cible de
  sensibilité hors de ]0, 1], NaN ou infinie est refusée (fonction et CLI).
- Audit du 20 nov. (soir), constat J : `predict.py` affiche le seuil appliqué à côté de chaque
  décision et, avec une politique « sensibilité », explique que « positif » veut dire « à
  examiner » et que plusieurs classes peuvent l'être. `--skin` ajoute aux avertissements
  (terminal et JSON) « aide en dermoscopie seulement ». Seuils et décisions inchangés.
- Audit du 20 nov. (soir), constats I, L, M : haut du README réécrit (rétine et peau, résultats
  actuels avec leurs réserves, résumé anglais) ; `DROITS_DONNEES.md` complété (DINOv2,
  PanDerm, MILK10k, DERM12345, tête PanDerm publiée, fichier dérivé de DDR sous
  CC BY-NC-SA 4.0).
- Audit du 19 nov., constat D : le chargeur commun (`load_embeddings`) exige pour les
  modèles peau (DINOv2-B/L, PanDerm) la transformation `SKIN_TRANSFORM`, sans adoption
  implicite, et ne demande plus la version du prétraitement du fond d'œil. Les caches
  ISIC 2019 DINOv2-B et PanDerm l'ont adoptée explicitement (`scripts/adopt_skin_transform.py`)
  après recalcul de 16 images (cosinus ≥ 0,99999976), marquée « supposée » ; les poids
  DINOv2-B locaux (`ba7954cb…`), autre fichier que celui du calcul Kaggle (`388c468b…`),
  redonnent les mêmes embeddings. Le cache DINOv2-L reste refusé (poids absents de ce PC).
  Embeddings, clés et empreintes des sources inchangés.
- Audit du 19 nov., constat E : `scripts/panderm_snapshot.py` fige les entrées des trois
  études PanDerm (empreintes des annotations, listes ordonnées clés/groupes/cibles,
  exclusions, embeddings utilisés, arguments, `pip freeze`) dans `results/panderm_inputs.json`
  et leurs scores dans `results/panderm_snapshot_*.npz` (local, non versionné). Reproduction
  exacte des AUROC du mélanome et des seuils archivés, têtes P et Q identiques à l'archive.
  `--check` signale toute entrée modifiée avant calcul.
- Audit du 19 nov., constat C : `verify_cache_sources.py` est strict. Un dossier de caches
  absent, une clé non contrôlée ou un cache sans aucune empreinte comparée donnent le
  statut « incomplet » et le code de sortie 1 (`--allow-partial` pour un contrôle partiel
  explicite). DERM12345 est couvert. Tests du programme complet.
- Audit du 19 nov., constat B : contrôle des images avant toute analyse de confirmation
  rendu obligatoire et documenté (GUIDE), plutôt qu'à chaque lecture (environ 35 min pour
  tous les caches). Bilan du 19 nov. conservé (`results/cache_sources_check.json`) :
  21 caches contrôlés, 0 image modifiée, 0 clé non contrôlée ; 13 non couverts.
- Audit du 19 nov., constat F : tests des études PanDerm (correspondance des diagnostics
  DERM12345, séparation par patient, critère) ; `panderm_snapshot.py` refuse un diagnostic
  DERM12345 inattendu, un identifiant en double, un patient manquant ou un nom d'image en
  double. Constat noté : 12 lésions DERM12345 « malignes » sans diagnostic précis sont
  comptées négatives pour toutes les classes, mélanome compris, comme le prévoyait le plan.
- Audit du 19 nov., constat G : le routeur refuse au chargement des poids non finis ou un
  seuil hors de ]0 ; 1], et ne rend jamais d'avis avec des probabilités non finies.
- Audit du 19 nov., documentation : `hf auth login` (saisie interactive) remplace
  `huggingface-cli login` dans le GUIDE et l'aide du téléchargement RETFound ; renvoi vers
  l'installation Windows ; seuils de flou de `configs/config.yaml` alignés sur ceux servis
  (4,16 fond d'œil, 6,33 peau).
- Audit du 19 nov., constat H : synthèse des seuils de P corrigée (cible 0,90 atteinte en
  sélection, non maintenue sur le reste d'ISIC 2020 ; quatre seuils évalués seulement).
- Passage sous Windows (16 nov.) : les 105 lectures/écritures de fichiers texte sans
  `encoding=` (dont les seuils lus par `predict.py`) passent en UTF-8 explicite ; Windows
  prenait cp1252 et pouvait planter sur « − » ou abîmer les accents des JSON. Règle ruff
  `PLW1514` pour l'imposer, `.gitattributes` (fins de ligne LF), `PYTHONUTF8=1` dans le
  GUIDE pour la console. Test IDRiD rendu indépendant du séparateur de chemin (`bc11964`).

### Ajouté
- `scripts/quality_backbone_comparison.py` (exploratoire, plan `b6376ca` avant calcul) :
  détecteur de qualité DeepDRiD sur DINOv2-B, Green ou RETFound. Critère non atteint sur la
  validation (Green +0,040 [−0,020 ; +0,096], RETFound +0,021 [−0,031 ; +0,077] d'AUROC) ;
  seconde lecture de l'évaluation favorable à Green (+0,101). Proposition inchangée
  (DINOv2-B, seuil 0,989). `results/quality_backbone_comparison.json`.
- `scripts/quality_ddr_embeddings.py` et `scripts/quality_ddr_validation.py` (plan `6eb7245`
  avant calcul) : validation du détecteur de qualité DeepDRiD sur DDR, base indépendante
  (1 151 images non gradables sur 13 673, embeddings calculés sur Kaggle). AUROC 0,803
  [0,787 ; 0,820], 17 % de fausses alertes au seuil 0,989, 67 % des non gradables signalées :
  les deux critères sont atteints. Limite : 44 % de fausses alertes au stade 4.
  `results/quality_ddr_validation.json`.
- `scripts/quality_ddr_second_reading.py` (seconde lecture, après les critères) : sensibilité,
  spécificité, VPP (0,26 à 0,989), VPN (0,96), F1, AUPRC, Brier et calibration avec IC ;
  fausses alertes par stade avec IC ; seuil réglé par site ; robustesse des groupes ; sur
  DeepDRiD, le dépistage n'est pas moins bon sur les images signalées.
  `results/quality_ddr_second_reading.json`. Préparés pour Kaggle : contrôle actuel sur DDR
  et relecture de 105 images (`scripts/quality_ddr_review_sample.py`,
  `scripts/quality_ddr_kaggle_extras.py`, `scripts/quality_ddr_review.py`,
  `notebooks/kaggle_quality_ddr_extras.ipynb`).
- Localisation dans `predict.py` (J60) : `--explain DOSSIER` enregistre, pour chaque maladie
  positive (3 au plus, `--explain-max`), une planche PNG (image | 5 % de pixels au plus fort
  score d'occlusion en cyan) et ajoute au JSON le logit, la taille du carré et la part de
  l'effet hors de la rétine. `Predictor.explain` réutilise `occlusion_map` sur le modèle et
  la tête servis (carré 1/7, pas 1/14, comme la mesure IDRiD). Contrôle
  `scripts/check_explain_reproduction.py` : mêmes cartes que la mesure du 6 novembre
  (écart ≤ 2×10⁻⁵, 3 images disponibles sur ce PC, `results/predict_check_explain.json`).
  Pas une segmentation ; rien de mesuré hors rétinopathie. Environ 20 s par carte (Green, CPU).
- Tête peau servie : PanDerm P (décision du 20 nov.). `predict.py --skin` charge
  `heads/isic2019_panderm_head.pt` (PanDerm-Large, ISIC 2019 seul) et le seuil
  « sensibilité » de la validation ISIC 2019 (`results/decision_isic2019_panderm.json`,
  seuils liés à la tête). `scripts/save_panderm_skin_head.py` réapprend la tête, vérifie
  son empreinte, les scores archivés (écart 0) et le seuil du mélanome de l'étude ;
  `src/pipeline/inference.py` accepte le modèle `panderm`. Chaîne complète image → score
  vérifiée sur 5 images (écart ≤ 3,5×10⁻⁶). Présentée comme aide en dermoscopie ;
  l'ancienne tête DINOv2-B reste disponible avec `--head`.
- `scripts/confirmation_deepdrid.py` : troisième confirmation rétine sur DeepDRiD (2 000
  images, 500 patients, base absente des pré-entraînements de Green et de RETFound), plan
  fixé le 20 nov. avant tout embedding (`310ec9f`). Résultats
  (`results/confirmation_deepdrid.json`) : Green − RETFound +0,035 [+0,017 ; +0,056],
  confirmé ; dépistage : sensibilité 0,946 [0,928 ; 0,961], spécificité 0,47. Sur les
  images de qualité suffisante, écart +0,014 [−0,008 ; +0,039] (secondaire).
- `scripts/panderm_p_thresholds.py` : seuils du mélanome de la tête PanDerm P (ISIC 2019
  seul) choisis sur les 20 % de patients d'ISIC 2020 tenus à l'écart ; plan fixé le 19 nov.
  avant calcul, après les résultats de Q (choix de P documenté comme décision a posteriori).
  Mesures sans critère sur DERM12345 et sur les 80 % restants d'ISIC 2020. Résultats
  (`results/panderm_p_thresholds.json`) : au seuil « sensibilité » d'ISIC 2020, sensibilité
  0,860 [0,825 ; 0,893] (cible 0,90 non maintenue) et spécificité 0,511 sur le reste d'ISIC
  2020 ; aucun des quatre seuils évalués ne donne de compromis retenu sur les deux bases.
- `scripts/panderm_derm12345.py` : tête peau PanDerm apprise sur ISIC 2019 + 80 % des
  patients d'ISIC 2020 (Q), plan fixé le 19 nov. avant tout calcul (option B, décision de
  l'auteur). Base externe DERM12345 (Turquie, CC BY, 12 345 dermoscopies, 400 mélanomes),
  absente de l'article PanDerm. Critère principal (J90) : AUROC du mélanome de Q, borne
  basse >= 0,80. Seuils du mélanome choisis sur les 20 % de patients d'ISIC 2020 tenus à
  l'écart (option C). Résultats (`results/panderm_derm12345.json`) : mélanome 0,953
  [0,937 ; 0,967], critère atteint ; Q − P mélanome +0,006 (non significatif), nævus −0,263 ;
  tête servie inchangée en attendant la décision.
- `scripts/panderm_external.py` : tête peau PanDerm (P) en validation externe, plan fixé
  le 18 nov. avant tout calcul, après validation au Point du 18-11. Critère principal :
  AUROC du mélanome de P sur ISIC 2020, borne basse ≥ 0,80 (critère de J90). Confirmation
  sur MILK10k : écart P − A, borne basse > 0. SLICE-3D exclue (ISIC 2024 fait partie du
  pré-entraînement de PanDerm). `embed` (scripts peau) utilise désormais la normalisation
  propre au modèle (PanDerm : écart-type rouge 0,228) ; inchangé pour DINOv2.
  Résultats (18 nov., `results/panderm_external.json`) : ISIC 2020, AUROC mélanome de P
  0,811 [0,788 ; 0,829], **critère principal non atteint** ; MILK10k, P − A +0,044
  [+0,029 ; +0,058], confirmation atteinte. La tête servie reste DINOv2-B.
- Empreinte du contenu des images source dans les caches d'embeddings (constat 6 de
  l'audit du 15 nov.). Chaque nouvel embedding porte l'empreinte de son image, et
  `EmbeddingCache.check_sources` refuse un cache dont une image a été remplacée sous la
  même clé. `scripts/verify_cache_sources.py` contrôle les caches dont les images sont
  locales (RFMiD, ODIR, ISIC 2019, Messidor-2, IDRiD) ; `--adopt` pose l'empreinte
  actuelle sur les embeddings historiques, marquée « supposée ». Appliqué le 17 nov. :
  14 caches, toutes les clés présentes, embeddings inchangés (le message du commit
  `5f385eb` indique 16 par erreur). Étendu le même jour à ISIC 2020, MILK10k,
  PAD-UFES-20 et SLICE-3D (lu dans son archive), dont les scripts enregistrent aussi
  l'empreinte des nouveaux embeddings : 18 caches sur 31 couverts. Restent APTOS,
  EyePACS, DDR (images absentes) ainsi que le routeur et la qualité (pas de fichier source unique).

### Documentation
- GUIDE, reprise sur un autre ordinateur : bilan du passage effectif au PC Windows
  (17 nov. : 6 lots par Google Drive, 12 bases, 224 tests réussis) et mise en garde
  DINOv2-B. Le fichier retéléchargé (`ed724e34…`) donne les mêmes embeddings mais il
  est refusé par la tête peau et le routeur : recopier l'original (`ba7954cb…`).
- Audit du 15 nov., constats 5 (reste) et 10 : le seuil qualité DeepDRiD vérifie que la
  relecture et le manifeste n'ont pas changé depuis le run principal, et les prochaines
  archives gardent les clés (`f80663c`). Notebooks : installation `pip` vérifiée (arrêt si
  échec), copie du dépôt protégée avant `reset --hard` ; manifeste avec `pip freeze`
  complet ; trois notebooks historiques sans manifeste signalés dans le GUIDE.
- Audit du 15 nov., constats 5 et 6 : la confirmation externe garde un instantané local
  (clés, groupes, stades, scores ; `results/confirmation_*.npz`, non versionné) et les
  empreintes des annotations (`8ee9b68`) ; les caches d'embeddings enregistrent la
  transformation (`SKIN_TRANSFORM`) et la version du prétraitement, adoptées comme
  « supposées » par les caches existants (`15df3bb`).
- Audit du 15 nov., constats 4 et 9 : IC du détecteur de qualité DeepDRiD groupés par
  patient (400 images pour 100 patients ; points inchangés, IC à peine plus larges,
  `scripts/quality_deepdrid_grouped_ci.py`) et des points de fonctionnement ODIR (965 images,
  504 patients ; `scripts/operating_points_grouped_ci.py`) ; contrôle des données restreintes étendu aux
  tableaux entiers et à tous les fichiers texte suivis (`8c2fd2f`).
- Audit du 15 nov. : une probabilité ou un poids non fini arrête la prédiction au lieu
  de donner « négatif » ; écarts de reproduction NaN refusés ; JSON écrits sans NaN
  (`fe37476`). Liaison stricte tête/seuils dans les scripts d'analyse
  (`src/pipeline/served_head.py`, `0e10a80`), chiffres Messidor-2 inchangés à la
  relance. Messidor-2 : fichiers homonymes et identifiants en double refusés
  (`c6bad2f`). Aide CLI et docstrings : réserve DDR et chiffres Messidor-2 du dépistage,
  décision « avertir » ; feuille de route au 16 nov. ; mise à jour DDR dans
  `DROITS_DONNEES.md`.
- DDR n'est pas une base externe pour RETFound-Green : son pré-entraînement (article,
  tableau S1) inclut AIROGS, DDR en entier et ODIR. La confirmation sur DDR du 12 nov. est
  biaisée en faveur de Green et les mesures du dépistage sur DDR peuvent être optimistes ;
  documenté dans README, fiche modèle et feuille de route, confirmation à refaire.

### Ajouté
- Confirmation sur IDRiD (13 nov., vue par aucun des deux modèles, plan fixé avant tout
  embedding) : Green − RETFound −0,001 [−0,017 ; +0,014], non confirmé ; dépistage
  `--dr-screening` : sensibilité 0,957 [0,934 ; 0,976], spécificité 0,48 (critère
  atteint). Poids RETFound utilisés en local, vérifiés identiques au cache.
  `scripts/confirmation_external.py`.
- Confirmation principale sur Messidor-2 (16 nov., même plan ; 1 744 images, 874
  examens) : Green − RETFound +0,080 [+0,048 ; +0,111], confirmé ; dépistage
  `--dr-screening` : sensibilité 0,832 [0,802 ; 0,859], spécificité 0,41 (critère
  atteint). Lecture de la liste officielle des examens et noms sans casse (`6ef54df`).
- Contrôle exploratoire des formats sur Messidor-2 (16 nov.) : à format égal, AUROC Green
  0,791 contre 0,747 (écart −0,044 [−0,066 ; −0,024]) ; décalage partiel entre formats,
  l'essentiel de la baisse reste. `scripts/messidor_format_check.py`.
- GUIDE : sources pour retélécharger IDRiD gradation, Messidor-2, ISIC 2020 et MILK10k.
- Tête peau sans les « unknown » d'ISIC 2020 (13 nov., plan fixé avant calcul) : sur
  MILK10k, mélanome −0,008, BCC −0,022, macro −0,005 face à la tête servie ; critère non
  atteint, hypothèse réfutée. `scripts/skin_transfer_labeled.py`.
- Tête peau ISIC 2019 + ISIC 2020, mesure sur MILK10k (13 nov., plan fixé avant
  téléchargement) : mélanome +0,017 [+0,008 ; +0,025] (critère atteint) et SCC +0,038,
  mais BCC −0,025, NV −0,039, macro −0,007. Remplacement de la tête servie suspendu à la
  décision. Tête actuelle sur MILK10k : mélanome 0,842.
  `scripts/skin_transfer_milk10k.py`.
- Contrôle du format ISIC 2020 (13 nov., plan fixé avant calcul) : écraser les images en
  256 × 256 ne change pas l'AUROC du mélanome sur le test ISIC 2019 (+0,000
  [−0,007 ; +0,007]) ; la baisse sur ISIC 2020 n'est pas un artefact de format.
  `scripts/skin_aspect_control.py`.
- Validation externe de la tête peau sur ISIC 2020 (13 nov., plan fixé avant
  téléchargement) : AUROC mélanome 0,788 [0,765 ; 0,808] contre 0,874 en interne ;
  critère (≥ 0,80) non atteint. Au seuil dépistage : sensibilité 0,85, VPP 0,03.
  Routeur : 0 image envoyée en fond d'œil. `scripts/isic2020_external.py`.
- Contrôle qualité de la peau (13 nov., plan fixé avant calcul) : flou au centre de
  l'image, seuil 6,33 (2e percentile ISIC 2019) ; 100 % du flou sigma 4 détecté, 3,2 % de
  fausses alertes ; actif dans `predict.py` pour la peau. Le flou coûte 0,05 d'AUROC au
  mélanome. `scripts/calibrate_skin_quality.py`, `check_skin_file`.
- Seuils de la tête peau (13 nov., plan fixé avant calcul) : choisis sur la validation
  ISIC 2019, liés à la tête (`results/decision_isic2019_dinov2b.json`) ; au test,
  mélanome 0,75 de sensibilité (F1) ou 0,94 (dépistage, VPP 0,32).
  `scripts/skin_decision_thresholds.py`.
- Dépistage RD, fausses alertes (13 nov., plan fixé avant calcul) : RETFound, fusion et
  moyenne Green + RETFound ne réduisent pas les fausses alertes sur DDR. La moyenne,
  sélectionnée en validation EyePACS (spécificité 0,41 contre 0,34), donne sur DDR un écart
  de spécificité de −0,008 [−0,020 ; +0,006] : critère non atteint, la tête Green servie
  reste. RETFound seul est moins bon partout (AUROC DDR 0,741 contre 0,833).
  `scripts/dr_screening_specificity.py`.
- `predict.py --dr-screening` : réglage dépistage RD (tête Green RFMiD + EyePACS et son
  seuil, politique sensitivity), enregistré par `scripts/save_dr_screening_head.py`, qui
  vérifie qu'il redonne exactement le seuil et les mesures sur DDR de l'analyse.
- Dépistage RD (12 nov., plan fixé avant calcul) : tête Green apprise sur RFMiD + EyePACS,
  seuil sur validation EyePACS : sensibilité sur DDR 0,87 [0,86 ; 0,88] (contre 0,27),
  spécificité 0,52 ; critère atteint. `scripts/dr_screening_sensitivity.py`.
- Décisions du 12 nov. : RETFound-Green modèle par défaut (RETFound gardé tant
  qu'il est meilleur quelque part) ; routeur actif par défaut dans `predict.py`, en
  avertissement (`--no-modality-check`) ; DDR cohorte de confirmation, EyePACS gardé en
  complément ; outil visé : tous les utilisateurs, sensibilité à améliorer.
- PAD-UFES-20 (12 nov., plan fixé avant calcul, 2 298 photos de smartphone) : routeur
  jamais vers le fond d'œil (critère atteint) mais 98-99 % en « dermoscopie » ; tête peau
  ISIC 2019 en transfert 0,667 contre 0,881 apprise sur place (−0,214 [−0,235 ; −0,196]) :
  ne se transpose pas aux photos de téléphone. `scripts/pad_ufes20_skin.py`.
- Socle à deux modalités (12 nov.) : `predict.py` accepte une tête peau
  (`heads/isic2019_dinov2b_head.pt`, DINOv2-B, ISIC 2019, redonne les scores du 9 nov.) ;
  le routeur vérifie le type de la tête. Poids DINOv2-B locaux et Kaggle vérifiés
  équivalents (embeddings identiques). `scripts/save_skin_head.py` ; chaîne peau testée
  avec un faux modèle léger (`tests/test_skin_prediction.py`, 3 tests).
- `predict.py --modality-check` (12 nov., désactivé par défaut) : le routeur de modalité
  avertit si une image déclarée fond d'œil n'en a pas l'air, sans jamais bloquer
  (proposition). `src/pipeline/modality_check.py`, 5 tests.
- DDR à résolution égale (12 nov., exploratoire, plan fixé avant calcul) : Green en
  224 px 0,758 contre RETFound 0,654, +0,104 [+0,095 ; +0,113] ; la résolution n'ajoute
  que +0,036. L'avance de Green ne tient pas qu'à la résolution sur DDR (contrairement à
  EyePACS). `scripts/ddr_resolution.py`, `notebooks/kaggle_ddr_green224.ipynb`.
- Routeur de modalité (12 nov.) : test sur 6 294 photos de peau sans dermatoscope
  (SLICE-3D), plan fixé avant le calcul. Aucune envoyée en fond d'œil (critère de
  sécurité atteint), mais 91-92 % classées « dermoscopie » : le routeur ne distingue pas
  une photo de peau d'une dermoscopie. `scripts/modality_router_skin_photo_stress.py`,
  [détails](docs/MODALITE.md#test-de-résistance--photos-de-peau-sans-dermatoscope-12-novembre-2026).
- Confirmation sur DDR (12 nov.) : plan fixé le 11 avant tout calcul, 12 522 images
  jamais vues. Green 0,794 contre RETFound 0,654 (tête RFMiD, toute rétinopathie),
  +0,139 [+0,130 ; +0,149], +0,139 [+0,118 ; +0,161] en regroupant par heure de prise :
  critère **confirmé**. Embeddings calculés deux fois sur Kaggle, identiques ; dataset
  vérifié contre l'archive officielle. `scripts/confirmation_ddr.py`,
  `results/confirmation_ddr.json`.
- Routeur de modalité (11 nov.) : test de résistance sur les 3 200 fonds d'œil de RFMiD,
  plan fixé avant le calcul. 2 envois en dermoscopie sur 2 531 images malades
  (0,08 % [0,01 % ; 0,29 %], critère « rare » atteint), tous deux sur la hyalose
  astéroïde (2 images AH sur 25). `scripts/modality_router_pathology_stress.py`,
  [détails](docs/MODALITE.md#test-de-résistance--fonds-dœil-pathologiques-de-rfmid-11-novembre-2026).
- Dermatologie (11 nov.) : faisabilité sur SLICE-3D Permissive (CC BY / CC0), DINOv2-B,
  découpage par centre : AUROC 0,836 dans les centres d'apprentissage, 0,758
  [0,662 ; 0,842] sur deux centres jamais vus (39 cas malins).

### Corrigé
- `predict.py` sans fichier de seuils : affiche « probabilité seule (pas de seuil) » au
  lieu de « preuve insuffisante ».
- Windows (12 nov.) : CI étendue aux tests rapides sous Windows (nouvel ordinateur) ; un
  seul test en échec, qui comparait un chemin avec le séparateur du système (corrigé,
  le code écrivait déjà des `/`). Installation sous Windows ajoutée au guide.
- Notebooks (audit du 9 nov., constat 11) : chaque zip de sortie de 9 notebooks contient
  `run_manifest.json` (commit réellement utilisé, révision demandée, plateforme, GPU,
  versions, empreinte de chaque fichier) ; le notebook échoue si le manifeste ne peut pas
  être écrit. `scripts/run_manifest.py`, 2 tests.
- IDRiD (audit du 9 nov., constat 8) : le manifeste des cartes inventorie désormais
  chaque image et chaque masque lus (empreinte SHA-256), masques HE/SE absents listés ;
  l'analyse vérifie cet inventaire contre les fichiers présents et refuse un écart.
  Archives antérieures signalées « non vérifiées ». Prendra effet au prochain run Kaggle.
- IDRiD (12 nov.) : archives du run Kaggle du 11 nov. vérifiées contre les fichiers
  d'origine (inventaire identique, 42 masques absents attendus, `inputs_check` dans
  `results/localization_idrid.json`) ; scores inchangés.
- IDRiD (10 nov.) : localisation relancée sur Kaggle pour obtenir le manifeste des
  archives (modèle, empreintes du checkpoint et des têtes, prétraitement, commit
  `93aa9d5`) ; cartes, tokens et logits identiques au bit près aux archives précédentes.
  Point restant de l'audit du 6 nov. ; l'inventaire des images et masques bruts n'est
  pas encore dans le manifeste (audit du 9 nov., constat 8).
- Audit du 9 nov. : identifiants et étiquettes APTOS/EyePACS retirés des fichiers suivis
  (4 archives de scores gardées en local ; tirages few-shot séparés du rapport
  `site_adaptation_aptos.json`) et test qui empêche leur retour, sur le contenu des
  fichiers. L'historique git n'est pas réécrit.
- Archives de prédictions validées avant tout calcul (clés uniques, dimensions,
  probabilités finies dans [0, 1]) : une liaison tête/seuils avec des NaN ou une
  comparaison avec des clés en double sont refusées (`src/eval/predictions.py`).
- Détecteur qualité, test humain : réponses « incertain » rapportées à part au lieu de
  compter comme « aucun défaut », taux par patient (3/18 et 4/18 au lieu de 3/19 et
  4/19) ; clés de cache versionnées pour les défauts simulés. Résultat initial archivé.
- Documentation : statut du routeur synchronisé, contrôle du routeur non indépendant
  signalé, équivalence des pixels ISIC bornée aux images testées, différence avec le
  score officiel ISIC précisée.

### Ajouté
- Score de confiance (J60, 10 nov.) : compromis cas manqués / fausses alertes pour 1 000
  personnes, par maladie, à 80, 90 et 95 % de sensibilité visée (seuils choisis sur la
  validation). `docs/CONFIANCE.md`, `scripts/operating_points.py`, 1 test.
- Routeur, test de résistance (10 nov.) : 800/800 fonds d'œil DeepDRiD reconnus, dont
  438 de qualité insuffisante, aucun vers la dermoscopie (probabilité max 0,001) ;
  l'erreur résiduelle (rétine très pathologique) n'est pas liée à la qualité d'image.
- Contrôle qualité, seuil d'avertissement (analyse secondaire) : à 10 % de fausses
  alertes fixées sur la validation DeepDRiD, 40 % des images insuffisantes repérées à
  l'évaluation (5 % pour le détecteur actuel) ; 21 % de fausses alertes sur ODIR.
- Contrôle qualité (10 nov.) : détecteur appris sur les notes d'experts de DeepDRiD
  (CC BY-SA 4.0, 1 062 images de qualité insuffisante). Évaluation : sensibilité 0,67
  contre 0,05 pour le détecteur actuel, spécificité 0,57 contre 0,97, AUROC 0,69
  [0,62 ; 0,75] ; défauts graves bien repérés. Transfert ODIR : 21/31 patients repérés
  (3/31 actuel) et 10/18 dans la relecture (4/18), avec plus de fausses alertes. Usage
  envisagé : avertissement, pas rejet. `src/data/deepdrid.py`, 2 tests.
- Routeur de modalité, protocole 2 (10 nov.) : groupes disjoints, inconnus médicaux
  (radiographies, frottis) à l'ajustement ; au test, 0/756 images médicales jamais vues
  (OCT, échographie, scanner) envoyées à un modèle spécialisé, 300/300 fonds d'œil
  DeepDRiD reconnus. Même erreur croisée qu'au protocole 1 (une rétine très pathologique
  vers la dermoscopie) : critère toujours non atteint. `docs/MODALITE.md`,
  `results/modality_router_v2.json`.
- Contrôle qualité (10 nov.) : détecteur appris sur de vrais défauts ODIR. Faute
  d'exemples de défauts généraux hors série relue, il apprend la poussière : 17/26
  patients repérés en validation (3/26 pour l'actuel), mais 25/110 fausses alertes ;
  défauts généraux non repérés. AUROC 0,68 [0,58 ; 0,77]. `results/quality_real_detector.json`.
- Contrôle qualité (9 nov.) : relecture humaine de 36 images ODIR en série équilibrée
  (défaut vu sur 16/18 images à mot-clé, 3/18 témoins) ; détecteur appris sur des
  défauts simulés, sans gain sur les vrais défauts (AUROC 0,56 [0,46 ; 0,67]).
  `docs/QUALITE_EXPOSITION.md`, `results/quality_learned_detector.json`. 7 tests.
- Routeur de modalité (J30, 9 nov.) : DINOv2-B figé, régression logistique à trois
  classes (fond d'œil, dermoscopie, inconnu) et seuil de confiance 0,9 fixés avant le
  run. Test sur d'autres sources : 499/500 fonds d'œil (RFMiD), 499/500 dermoscopies
  (ISIC test), 500/500 photos ordinaires rejetées. Critère « aucune erreur croisée » non
  atteint (un fond d'œil très pathologique envoyé en dermoscopie). Non branché
  automatiquement dans `predict.py`. `docs/MODALITE.md`, `results/modality_router.json`,
  `scripts/train_modality_router.py` ; le placeholder MobileNet est remplacé. 4 tests.
- Dermatologie, contrôle ajouté après le run : 78 images du test ISIC ne sont jamais
  notées par le challenge (au moins une est un dessin) ; sans elles, ou sur les 5 920 images du score
  final officiel, PanDerm − DINOv2-L reste à +0,037 et +0,038.
- Défauts réels ODIR (9 nov.) : annotations techniques originales réassociées
  aux splits par patient, 24 préannotations visuelles provisoires du train
  conservées localement, étude de 463 images. Aucun gain de détection avec
  l'union luminosité/flou aux seuils fixés ; seulement 2 patients « low image
  quality » en validation. Résultats agrégés dans `results/quality_real_defects.json`,
  aucune nouvelle règle de rejet. Huit cas de test ajoutés ; 23 tests ciblés réussis.
- Diagnostic exploratoire d'exposition (J30) : `src/pipeline/exposure.py`,
  `scripts/quality_exposure_diagnostics.py` et `docs/QUALITE_EXPOSITION.md`.
  Premier calcul sur 120 images du train ODIR, cinq perturbations RGB fixées
  avant le run ; statistiques agrégées, sans nouveau seuil ni règle de rejet.
  Six cas de test ajoutés ; 15 tests ciblés exposition/qualité réussis.
- Résultats dermatologiques ISIC 2019 (9 nov.) : PanDerm-Large, DINOv2-L et
  DINOv2-B figés, même sonde linéaire et protocole défini avant le run.
  PanDerm − DINOv2-L : AUROC macro +0,037 [+0,030 ; +0,043] sur le test officiel.
  Résultats, gains par classe et réserves dans `docs/DERMATOLOGIE.md` ; JSON archivé,
  scores individuels conservés localement.
- Provenance des prochains rapports de neuf scripts d'analyse et de fine-tuning :
  commit, Python et versions des bibliothèques. Avec `--external-only`, provenance
  de l'évaluation et empreinte de l'artefact séparées du run d'entraînement.
  Deux cas de test ajoutés ; suite complète : 132 tests réussis le 9 novembre.
- Dermatologie, socle initial : `src/data/isic_dataset.py` (ISIC 2019, groupes par lésion),
  `src/models/timm_backbones.py` (DINOv2 ; Green y passe, résultats inchangés),
  `extract_embeddings.py --dataset isic2019 --backbone dinov2`. 3 tests.
- `load_embeddings` : chargeur d'embeddings commun aux analyses (configuration et
  complétude vérifiées), point restant de l'audit du 6 nov. Résultats inchangés. 1 test.
- `docs/DERMATOLOGIE.md` : choix des modèles (PanDerm, DINOv2, Derm Foundation, MONET)
  et des jeux ISIC pour la seconde indication, licences comprises.
- Notebooks : clonage possible d'un dépôt privé (secret `GITHUB_TOKEN`, jamais
  affiché) et révision du code fixable (`REVISION`), point restant de l'audit du 6 nov.
- Green à résolution égale : `RETFoundGreenBackbone` accepte une autre taille
  d'image (encodages de position interpolés, 392 px inchangé),
  `green_analysis.py --green-size 224`, `notebooks/kaggle_green_224.ipynb`. 1 test.
  Résultat du 8 nov. : EyePACS 0,680 contre 0,661 (+0,019 [−0,001 ; +0,038]),
  APTOS à format égal +0,014 [−0,004 ; +0,030], test RFMiD +0,002 : aucun gain
  démontré à 224 px. Fiche du modèle : « Green non servi » corrigé (audit du 6 nov.).
- RETFound à 384 px : `green_analysis.py --retfound-size 384`,
  `notebooks/kaggle_retfound_384.ipynb`. Résultat du 9 nov. : EyePACS 0,651 contre
  0,661 à 224 px (−0,010 [−0,020 ; −0,001]), APTOS 0,769 contre 0,827 ; Green à
  392 px reste devant (+0,075 [+0,053 ; +0,095] sur EyePACS).
- `docs/DROITS_DONNEES.md` : licences des modèles et des données (fond d'œil, ISIC),
  et points à trancher pour un usage en entreprise.

## [1.1.0] — 2026-11-06

### Ajouté
- Fine-tuning partiel de RETFound : `src/models/finetune.py` (4 derniers
  blocs et tête entraînables, partie figée sans gradient, augmentations
  avec masque commun réappliqué), `scripts/finetune_retfound.py`
  (configuration fixée à l'avance), `scripts/finetune_analysis.py`
  (comparaison appariée avec la tête linéaire, APTOS à format égal),
  `notebooks/colab_finetune_retfound.ipynb`. 4 tests. Résultats du 5 nov. :
  test RFMiD 0,873 (+0,026 [+0,014 ; +0,041] sur la tête linéaire) ; APTOS
  0,974 globale (+0,148) mais −0,012 [−0,026 ; +0,002] à format égal.
  `finetune_analysis.py` : bootstrap par groupes de doublons d'APTOS,
  différences appariées globale et à format égal, AUROC par format.
- Seconde validation externe, EyePACS : `src/data/eyepacs_dataset.py`
  (images extraites seulement, bootstrap par patient),
  `notebooks/colab_external_eyepacs.ipynb` (2 500 patients tirés au
  hasard). `extract_embeddings.py` accepte EyePACS et enregistre patient et
  format d'image ; `external_validation.py --external aptos|eyepacs`, plis
  du diagnostic groupés par patient. 2 tests.

- Résultats EyePACS (5 nov., 2 500 patients) : tête RFMiD 0,661
  [0,639 ; 0,683], ODIR 0,684, multi-source 0,675 ; à format égal 0,680 pour
  RFMiD ; tête entraînée dans EyePACS 0,785. `external_validation.py` ajoute
  l'AUROC à format égal et l'AUROC de chaque stade contre le stade 0.
  Réserve documentée : le pré-entraînement de RETFound inclut Kaggle EyePACS.
- Notebook EyePACS : téléchargement et extraction vérifiés, erreurs visibles.

- RETFound-Green : `src/models/retfound_green.py`,
  `extract_embeddings.py --backbone green` (et `--dataset rfmid`),
  `scripts/green_analysis.py` (comparaison appariée avec RETFound),
  `notebooks/colab_green_finetune_eyepacs.ipynb` et sa version Kaggle. 4 tests.
- `finetune_retfound.py --eyepacs-root`, `--external-only` (ex `--aptos-only`) ;
  `finetune_analysis.py` traite aussi EyePACS.

- Résultats du 6 nov. : fine-tuning sur EyePACS 0,650 contre 0,661
  (−0,012 [−0,031 ; +0,006]) ; RETFound-Green sur EyePACS 0,726 contre 0,661
  (+0,065 [+0,043 ; +0,085]), sur APTOS 0,958 contre 0,827, test RFMiD 0,871
  contre 0,846 (+0,025 [−0,001 ; +0,048]). Plafond dans EyePACS inchangé
  (0,786 contre 0,785). `notebooks/kaggle_green_finetune_eyepacs.ipynb`.

- `predict.py` : choix du modèle par la tête (RETFound ou RETFound-Green),
  `scripts/train_green_head.py`, `decision_metrics.py --variant`,
  `results/decision_rfmid_green.json`. Vérifié avec les vrais poids (écart
  ≤ 6×10⁻⁶ sur 20 images). 2 tests.

- Localisation sur IDRiD : `src/data/idrid_dataset.py`, `crop_mask_annotation`
  (même géométrie que `crop_mask`), `src/explainability/localization.py`,
  `scripts/localization_maps.py`, `scripts/localization_analysis.py`,
  `notebooks/kaggle_localization_idrid.ipynb`. 13 tests. Résultats : occlusion
  contre lésions, écart à la position +0,016 [−0,004 ; +0,039] pour RETFound,
  +0,083 [+0,055 ; +0,110] pour Green ; segmentation (AP, test) disque optique
  0,597 et 0,919, exsudats durs 0,425 et 0,651.

### Modifié
- Page GitHub : présentation, résumé en anglais, planche d'exemples, données et
  structure à jour. `LICENSE` réduit au texte officiel ; copyright et attributions
  dans `THIRD_PARTY_NOTICES.md`. GitHub affiche « Other » pour cette licence : voir
  le badge et le README.

### Corrigé (troisième audit, 6 novembre 2026)
- **Seuils** : liés à l'identité exacte de la tête (SHA-256 de ses poids) et à son
  contrat ; `decision_metrics.py --head` exige la preuve par les embeddings, en
  validation et en test. Une sonde seule laissait passer une tête aux poids
  différents. Fichiers `decision_*.json` régénérés, chiffres identiques.
- **Few-shot** : plis internes groupés, tirages archivés. Sensibilités et
  spécificités des têtes réentraînées inchangées à ±0,01.
- **Cache** : métadonnées adoptées marquées `assumed_not_verified` ; analyses Green
  contrôlées par leur configuration.
- **IDRiD** : dossiers et masques obligatoires refusés s'ils manquent, découpage
  officiel contrôlé, enrichissement sur exactement la surface annoncée (RETFound
  disque optique ×4,7 au lieu de ×4,5), cibles et probabilités du test archivées.
- **Fine-tuning** : `--external-only` refuse un artefact préparé autrement.
- **Provenance** : commit et versions dans les résultats régénérés ;
  `green_predictions.npz` et `localization_predictions.npz` permettent de recalculer.
- **Textes** : fiche du modèle structurée par variante ; « plafond » remplacé par la
  performance d'une sonde ; format présenté comme indicateur indirect de l'appareil.

### Corrigé (second audit, 5 novembre 2026)
- **Doublons d'images dans APTOS** : 122 groupes d'embeddings identiques
  (249 images, 6,8 %), dont 67 à cheval entre les moitiés « site » et
  « rapport ». `src/eval/duplicates.py` regroupe doublons exacts et quasi
  exacts (cosinus >= 0,999) avec les patients ; découpages, plis et
  bootstraps d'APTOS se font par ces groupes. Mesure externe inchangée
  (0,827) ; à format égal, la tête RFMiD passe de 0,942 à **0,919** et les
  têtes adaptées de 0,934-0,945 à 0,906-0,912 (moins bien que la tête
  RFMiD).
- Adaptation au site : seuil few-shot choisi hors échantillon (validation
  croisée interne sur les N images), plus sur les images d'ajustement.
- Seuils liés à la tête : sonde de tête enregistrée par
  `decision_metrics.py --head` (avec vérification sur la validation),
  refus par `predict.py` d'une autre tête ou d'un seuil hors [0, 1] ;
  `--allow-unverified-thresholds` pour un fichier historique.
- `--reject-unusable` : l'image refusée n'est plus passée dans le modèle.
- Cache d'embeddings : clés en double et valeurs non finies refusées ; les
  scripts d'analyse vérifient la configuration comme le pipeline principal.
- Occlusion : IC de la différence appariée par bootstrap sur les patients
  (DMLA −65 % [−77 ; −45]).
- Fine-tuning : artefact complet (taille d'image, prétraitement et sa
  version, empreinte du checkpoint de base, paramètres entraînés),
  `load_finetuned_state` avec test aller-retour ; comparaison refusant des
  classes ou des images différentes.
- Décisions : « assez de cas pour fixer un seuil » (validation) et « assez
  de cas pour l'évaluer » (test) distingués.
- Formulations : « format d'image d'origine, indicateur indirect de
  l'acquisition » au lieu d'« appareil » ; résultat à format égal présenté
  comme exploratoire, couverture par format publiée.
- CI : la vraie cause des échecs des tests lents était un disque plein
  (checkpoints aléatoires de 1,2 Go conservés par pytest) ; dossiers
  temporaires vidés après chaque exécution.

### Modifié
- `results/external_aptos.json` régénéré avec les champs génériques
  (`external_*`) ; chiffres identiques (diagnostic « à adresser » 0,966 ->
  0,967, plis désormais groupés).
- CI : un échec des tests lents s'affiche en annotation (nom du test et
  erreur) ; un fichier sans test lent sélectionné n'est plus une erreur.

## [1.0.0] — 2026-11-05

Première version taguée. Socle fond d'œil complet et évalué : corrections
issues de l'audit du 4 novembre 2026, contrôles de robustesse, métriques de
décision, prédiction sur image nouvelle, seuil de flou calibré, validation
externe sur APTOS 2019.

### Licence
- Dépôt sous **CC BY-NC 4.0** (`LICENSE`), cohérente avec RETFound, dont
  deux fichiers sont adaptés.

Corrections issues de l'audit du 4 novembre 2026. Résultats publiés
inchangés : prédictions identiques à 5·10⁻⁷ près (RFMiD et ODIR, validation
et test), étiquettes identiques.

### Corrigé
- Contrôle qualité : la résolution était mesurée après redimensionnement en
  224×224 (jamais trop petite) et le flou en convention BGR alors que les
  images sont en RGB. Il lit maintenant le fichier d'origine et mesure le
  flou sur la rétine à échelle fixe, sans le bord du disque.
- Cache d'embeddings : recherche des images manquantes quadratique en nombre
  d'images ; un checkpoint ou un prétraitement modifié sous le même nom
  réutilisait silencieusement des embeddings périmés (empreinte ajoutée).
- Chargement des poids : le repli sans `weights_only` (pickle) était
  automatique pour n'importe quel fichier. Il essaie d'abord en autorisant
  seulement `argparse.Namespace`, puis n'accepte le chargement complet que
  pour un fichier du dossier officiel ou avec `--trust-checkpoint`.
- Notebook : une erreur de `run_baseline.py` passait inaperçue (`| tee`
  renvoie le code de `tee`) ; chaque étape vérifie maintenant sa sortie.
- ODIR : une cellule de mots-clés vide devenait la classe O ; elle lève
  maintenant une erreur. Casse des mots-clés normalisée ; un nom de fichier
  sans `_left`/`_right` est refusé au lieu d'être pris pour l'œil droit.

### Modifié
- `--epochs` vaut 30 par défaut (réglage des résultats publiés, au lieu de 5).
- `--head-batch-size` (défaut 16) rend explicite la taille des mini-batchs
  de la tête ; `--batch-size` ne règle que l'extraction.
- JSON de résultats : métriques sous `eval` (`val` gardé pour
  compatibilité) et `manifest` (commit, empreinte du checkpoint, version du
  prétraitement, réglages, versions). Mêmes informations dans la tête
  sauvegardée.

### Ajouté
- `scripts/device_recalibration.py` et `results/device_recalibration.json` :
  recalibrage des scores (ou embeddings) par appareil, sans étiquette, sur
  le transfert RFMiD <-> ODIR. Pas de gain démontré (RFMiD -> ODIR : +0,003
  [-0,017 ; +0,022] au test ; le gain de validation ne se confirme pas) :
  entre ces bases, le transfert n'échoue pas à cause d'un décalage par
  appareil.
- `scripts/aptos_device_check.py`, `notebooks/colab_aptos_formats.ipynb`
  et `results/aptos_device_check.json` : contrôle à appareil égal sur
  APTOS (format d'image d'origine). Dans APTOS, l'appareil donne presque
  le diagnostic (lien 0,336) ; les têtes entraînées avec des images APTOS
  s'en servent (AUROC 0,98-0,99 globale, 0,934-0,964 à appareil égal) ; la
  tête RFMiD reconnaît la maladie à appareil égal (0,942) mais ses scores
  se décalent selon l'appareil (globale 0,830).
- `scripts/site_adaptation.py` et `results/site_adaptation_aptos.json` :
  adaptation à un nouveau site sur APTOS coupé en deux (site / rapport).
  Sans étiquette (centrage, CORAL) : pas de gain ; seuil recalibré avec 50
  images : sensibilité 0,91 mais spécificité 0,39 ; tête réentraînée avec
  50 images : AUROC 0,981, gain suspect à cause du biais d'acquisition
  d'APTOS (analyse de structure ajoutée à `external_validation.py`).
- `results/external_aptos.json` : validation externe de la rétinopathie
  diabétique sur APTOS (3 662 images). AUROC 0,827 (tête RFMiD, 0,947 sur
  son test), 0,526 (ODIR), 0,738 (multi-source) ; seuils non
  transposables (sensibilité 0,51 au lieu de 0,90) ; diagnostic : 0,995
  avec une tête entraînée dans APTOS.
- Validation externe sur APTOS 2019 (rétinopathie diabétique) :
  `src/data/aptos_dataset.py`, `scripts/extract_embeddings.py` (GPU),
  `scripts/external_validation.py` (CPU, seuils hérités de la validation
  d'origine) et `notebooks/kaggle_external_aptos.ipynb`.
- `scripts/calibrate_quality.py` et `results/quality_calibration.json` :
  seuil de flou calibré à 4,16 (2e percentile des images d'entraînement
  ODIR acceptables), désormais par défaut (`DEFAULT_BLUR_THRESHOLD`) dans
  `run_baseline.py` et `predict.py`. Détecte 79 à 90 % du flou franc simulé,
  signale 1,9 % d'ODIR et 0,1 % de RFMiD ; ne détecte pas les 21 images
  « low image quality » d'ODIR (AUROC 0,51), dont le défaut n'est pas le
  flou ; perte du modèle indépendante de la netteté. `openpyxl` en
  dépendance de développement (annotations d'origine d'ODIR).
- `scripts/robustness_checks.py` et `results/robustness_checks.json` :
  appareil retrouvé à partir des embeddings, AUROC à appareil égal
  (`stratification_gap` dans `src/eval/metrics.py`), transfert entre RFMiD
  et ODIR pour la rétinopathie diabétique, la DMLA et la myopie.
- `results/occlusion_population_odir.json` : occlusion sur échantillon tiré
  au hasard (ODIR, Kaggle T4) ; DMLA hors rétine 77 % → 12 % (apparié −65 %
  [−75 ; −50]). `results/predict_check_odir.json` : `predict.py` avec les
  vrais poids redonne les probabilités de l'entraînement (écart ≤ 10⁻⁶).
  `results/results_odir_{none,crop-mask}.json` régénérés avec manifeste
  (mêmes AUROC).
- `scripts/occlusion_population.py` : occlusion sur un échantillon tiré au
  hasard (malades et sains, erreurs comprises), mêmes images pour plusieurs
  têtes, différence appariée ; `notebooks/kaggle_gpu_checks.ipynb` l'enchaîne
  sur ODIR (`none` contre `crop-mask`) avec le contrôle de `predict.py`
  sur les vrais poids.
- `predict.py` et `src/pipeline/inference.py` : prédiction sur une image
  nouvelle avec la même chaîne que l'entraînement (contrôle qualité,
  prétraitement de la tête, RETFound, tête), décision par maladie avec les
  seuils de la validation, refus d'une tête incompatible (checkpoint ou
  version du prétraitement), option `--reject-unusable`.
- `src/eval/decision.py`, `scripts/decision_metrics.py` et
  `results/decision_{rfmid,odir}.json` : seuils par maladie choisis sur la
  validation (F1 maximal ou sensibilité ≥ 0,90), sensibilité, spécificité,
  VPP, VPN, faux positifs et négatifs au test, précision moyenne, Brier,
  ECE, courbes de fiabilité et température ; maladies à moins de 10
  positifs marquées « preuve insuffisante ».
- `scripts/domain_remedies.py` et `results/domain_remedies.json` : remèdes
  comparés sur la validation (normalisation par base, effacement linéaire
  de l'appareil LEACE, tête multi-source) ; tête multi-source retenue et
  lue une fois sur le test.
- `scripts/sweep_head.py` et `results/sweep_head_{rfmid,odir}.json` :
  archive du balayage des réglages de la tête (train et validation
  seulement).

## [0.1.0] — 2026-11-04

Jamais taguée : intégrée dans la 1.0.0. Premier jalon : socle fond d'œil de bout en bout avec les vrais poids RETFound.

### Ajouté
- `run_baseline.py`, point d'entrée unique : contrôle qualité, embeddings
  RETFound figés sur GPU, tête multi-label, AUROC et F1 macro, gap
  train − validation, graine fixée (`--seed`), export JSON (`--results-json`).
- Loaders RFMiD et ODIR sur la structure Kaggle réelle ; étiquettes ODIR par
  œil (`--odir-labels`), split par patient.
- Script Grad-CAM sur les prédictions de la tête entraînée
  (`scripts/gradcam_examples.py`, planches pas encore produites), sauvegarde
  de la tête (`--save-head`).
- `--eval-split test` : évaluation sur le jeu de test officiel RFMiD.
- Intervalles de confiance à 95 % des AUROC (bootstrap sur les patients),
  nombre de positifs par classe, alerte sous 10 positifs.
- `--predictions` : probabilités image par image ; `scripts/compare_predictions.py`
  compare deux runs par différence d'AUROC appariée.
- Split ODIR 70/15/15 par patient (`--odir-test-fraction`, `--eval-split test`
  pour ODIR) : validation inchangée, test tiré dans l'ancien train.
- Cache d'embeddings (`--embeddings-cache`) : le backbone n'est chargé que
  pour les images absentes du cache.
- Notebook : compare `none` et `crop-mask` en un run, cache sur Google Drive,
  test final protégé par `RUN_TEST`.
- Prétraitement commun `--preprocess crop-mask` : recadrage sur la rétine et
  masque identique pour toutes les images, contre le raccourci d'acquisition
  (format d'image lié à la maladie dans ODIR).
- Test d'occlusion (`scripts/occlusion_examples.py`, cellule Colab 5 bis) :
  contrôle des cartes Grad-CAM sur les mêmes images, avec mesure de
  l'effet du fond.
- Notebook Google Colab (poids via `HF_TOKEN`, données via kagglehub).
- Résultats finaux (`crop-mask`, test lu une seule fois) : AUROC macro
  **0,846** sur le test RFMiD (validation 0,864) et **0,848** sur le test
  ODIR (validation 0,861). Premiers résultats avec `none` : RFMiD 0,858
  (validation) et 0,832 (test) ; ODIR 0,845 avec étiquettes par œil, 0,806
  avec étiquettes patient (split 85/15).
- Notebook utilisable sur Kaggle comme sur Colab (secrets, cache local, zip
  des sorties).
- CI (lint ruff puis tests), `pyproject.toml`, `pre-commit`, carte du modèle,
  guide d'utilisation, test du classifieur de modalité.

### Modifié
- `--preprocess crop-mask` devient le défaut : sur la validation, il fait
  +0,020 d'AUROC sur ODIR (IC [+0,011 ; +0,030]), sans coût sur RFMiD, et
  ramène l'effet d'occlusion de la DMLA d'ODIR sur la rétine (92 % → 5 %
  hors champ). `--preprocess none` reproduit les premiers chiffres.

### Corrigé
- Planche d'occlusion : le « Δ » s'affichait en carré (absent de la police).
- La loss affichée à chaque epoch est la moyenne de l'epoch, plus celle du
  dernier batch.
- Occlusion avec `crop-mask` : champ rétinien = masque commun exact, plus un
  seuillage qui comptait les zones sombres de la rétine comme du fond.
- `scripts/download_rfmid_odir.py` copie ou relie les données (kagglehub) au
  lieu de déplacer les fichiers source.
- Un checkpoint RETFound auquel il manque des poids de l'encodeur était
  chargé en silence (couches aléatoires) : il est maintenant refusé.
- Le contrôle qualité annonçait des images « rejetées » qui restaient dans
  le jeu : il les signale désormais comme telles, sans filtrer.
- Normalisation ImageNet manquante avant RETFound.
- Plantage sur GPU (tête sur `cuda`, embeddings de validation sur CPU).
- Grad-CAM inopérant sur backbone gelé (entrée non dérivable).

### Retiré
- `scripts/smoke_test.py`, doublon du mode synthétique de `run_baseline.py`.
- Évaluation AUROC dupliquée dans `run_baseline.py`, remplacée par
  `src/eval/metrics.py`.
- Dépendances inutilisées (`albumentations`, `pyyaml`, `tqdm`).
