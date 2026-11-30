# Contexte : besoin, acteurs, cadre et positionnement

*Sources lues le 30 novembre 2026. Les chiffres viennent des sources citées, pas du projet ;
les communiqués d'entreprise sont signalés comme tels. Ce document décrit le contexte d'un
projet de recherche non commercial : il ne contient aucune projection de chiffre d'affaires.*

## Le besoin

### Rétinopathie diabétique

- **Dans le monde** : environ 103 millions d'adultes avaient une rétinopathie diabétique en
  2020, dont 28,5 millions avec une atteinte menaçant la vue ; 160 millions sont projetés en
  2045. Elle touche 22 % des personnes diabétiques ([Teo et al., *Ophthalmology*,
  2021](https://pubmed.ncbi.nlm.nih.gov/33940045/)).
- **En France** : 4,2 millions de personnes étaient prises en charge pour un diabète en 2021
  (Assurance maladie, cité par une [thèse de 2025](https://pepite-depot.univ-lille.fr/LIBRE/Th_Medecine/2025/2025ULILM001.pdf)).
  La HAS recommande un fond d'œil tous les ans, ou tous les deux ans pour les patients
  équilibrés, et admet la lecture différée de photographies
  ([HAS, 2011](https://has-sante.fr/jcms/c_1028305/fr/depistage-de-la-retinopathie-diabetique-par-lecture-differee-de-photographies-du-fond-d-oeil)).
  En 2014, seulement 61 % des diabétiques avaient eu un examen ophtalmologique dans les deux
  ans, pour un objectif de 80 % ([Le Quotidien du médecin](https://www.lequotidiendumedecin.fr/liberal/honoraires/pathologies-chroniques-meilleur-suivi-global-des-diabetiques-le-fond-doeil-revoir)).
  Chiffre ancien : la valeur actuelle reste à vérifier dans le rapport « Charges et produits »
  de l'Assurance maladie.

### Mélanome

- **En France** : près de 17 900 nouveaux cas de mélanome cutané en 2023 ; le nombre annuel
  de cas a été multiplié par 5,4 chez l'homme et par 3,4 chez la femme depuis 1990
  ([Santé publique France](https://www.santepubliquefrance.fr/cancers-de-la-peau/donnees)).
- **Accès au dermatologue** : 61 jours d'attente en moyenne en 2017, et plus de six mois dans
  10 % des cas ([DREES 2018, repris par Previssima](https://www.previssima.fr/actualite/acces-aux-soins-il-faut-en-moyenne-2-jours-pour-voir-un-generaliste-et-52-pour-consulter-un-ophtalmologiste.html)).
  Les estimations plus récentes vont de 32 à 95 jours selon la méthode (données de plateformes
  de rendez-vous, appels « patient mystère ») : l'ordre de grandeur est de un à trois mois.

## Les acteurs existants

| Produit | Usage | Statut | Performances annoncées |
|---|---|---|---|
| LumineticsCore (ex-IDx-DR), Digital Diagnostics | rétinopathie diabétique, sans lecture par un médecin | autorisé par la FDA en 2018 (De Novo), le premier de ce type ([communiqué](https://www.digitaldiagnostics.com/fda-permits-marketing-of-lumineticscore-formerly-known-as-idx-dr-for-automated-detection-of-diabetic-retinopathy-in-primary-care/)) | sensibilité 87 %, spécificité 90 % (étude pivot) |
| EyeArt, Eyenuk | rétinopathie diabétique, autonome | autorisé par la FDA après IDx-DR ([AAO](https://aao.org/headline/autonomous-diabetic-retinopathy-screening-system-g)) | sensibilité 96 %, spécificité 88 % |
| AEYE-DS, AEYE Health | rétinopathie diabétique, caméra portable | autorisé par la FDA en 2022 (caméra de table) puis en avril 2024 (caméra portable) ([Ophthalmology Times](https://www.ophthalmologytimes.com/view/aeye-health-receives-fda-clearance-for-first-ever-fully-autonomous-ai-for-portable-dr-screening)) | sensibilité 92 %, spécificité 94 % (communiqué) ; remboursé aux États-Unis (code CPT 92229) |
| OphtAI, Evolucare et ADCIS (France) | rétinopathie, glaucome, DMLA chez le diabétique | marqué CE en 2019, puis selon le règlement MDR en décembre 2025 ([Evolucare](https://www.evolucare.com/en/?p=25555471)) | appris sur plus de 80 000 images OPHDIAT (AP-HP) ; étude prospective en cours |
| DermaSensor | cancers de la peau, en médecine générale | autorisé par la FDA en janvier 2024, premier de ce type ([STAT](https://www.statnews.com/2024/01/17/fda-ai-skin-cancer-medical-device-dermasensor/)) | sensibilité 95,5 % sur 224 lésions à haut risque ; pas un critère de diagnostic à lui seul |

**Ce que cela veut dire pour Visual Health** : le dépistage de la rétinopathie par IA est un
marché déjà occupé par des produits autorisés, avec des spécificités de 88 à 94 %. Celle de
Visual Health est de 0,41 à 0,48 par image (0,58 par patient sur DeepDRiD) : **le projet n'est
pas un concurrent de ces produits** et ne cherche pas à l'être.

## Cadre réglementaire

- **Dispositif médical (Europe)** : un logiciel qui fournit des informations utilisées pour
  des décisions de diagnostic relève au moins de la classe IIa (règle 11 du règlement
  2017/745, MDR), et de la classe IIb ou III si une erreur peut entraîner une dégradation
  grave ou irréversible ; un logiciel de détection du cancer peut ainsi être classé III
  ([Johner Institute](https://www.johner-institute.com/articles/regulatory-affairs/mdr-rule-11-software/),
  guide MDCG 2019-11). Il faut alors un organisme notifié et une évaluation clinique. Une
  modification de la règle 11 a été proposée par la Commission (COM(2025) 1023) ; son
  adoption reste à vérifier.
- **IA à haut risque** : un logiciel médical d'IA qui passe par un organisme notifié est aussi
  un système à haut risque au sens du règlement européen sur l'IA (même source).
- **Visual Health** reste hors de ce cadre parce que c'est un outil de recherche, sans usage
  clinique ni mise sur le marché.

## Positionnement

### Ce que le projet apporte

- **Une méthode, plus qu'un produit** : modèles de fondation figés, plans fixés avant calcul,
  validation externe systématique, contrôle des quasi-doublons et des biais de
  pré-entraînement. C'est utile à une équipe clinique qui veut évaluer honnêtement une IA sur
  ses propres images.
- **Un constat mesuré et transférable** : les seuils de décision ne se transposent pas d'un
  appareil à l'autre (voir [ADAPTATION_SITE.md](ADAPTATION_SITE.md)). C'est la question que
  tout site doit régler avant d'utiliser une IA d'imagerie.
- **Plusieurs modalités sur un même socle** : rétine et peau aujourd'hui, et une troisième
  indication possible (glaucome, Fabry ou TSA, voir [TROISIEME_INDICATION.md](TROISIEME_INDICATION.md)).
  Les maladies rares (Fabry) et le TSA sont des sujets où les produits existants sont absents.
- **Un coût de calcul faible** : environ 0,5 s par image sur un ordinateur portable sans carte
  graphique ; une tête s'apprend en 10 s sur 12 000 images (mesures du 30 novembre 2026).

### Publics visés

| Public | Ce qui l'intéresse | Document |
|---|---|---|
| Équipes cliniques et de recherche (partenaires) | évaluer une IA sur leurs images, publier | [PARTNERS.md](PARTNERS.md) (anglais) |
| Sites qui veulent adapter l'outil | données à fournir, coût, résultat obtenu | [ADAPTATION_SITE.md](ADAPTATION_SITE.md) |
| Tuteur, jury, lecteurs non spécialistes | comprendre les résultats et leurs limites | [GLOSSAIRE.md](GLOSSAIRE.md), README |

### Ce qui bloquerait une version commerciale

- **Licences** : RETFound (CC BY-NC 4.0), PanDerm (poids CC BY-NC-ND 4.0), ISIC et MILK10k
  (CC BY-NC) n'autorisent que l'usage non commercial. Une version commerciale demanderait
  d'autres modèles ou d'autres données, ou de nouvelles licences, et donc de refaire toutes
  les validations.
- **Réglementation** : marquage CE en classe IIa au moins, étude clinique, système qualité,
  surveillance après la mise sur le marché.
- **Performance** : la spécificité du dépistage de la rétinopathie est loin de celle des
  produits autorisés.

Le projet reste donc une démonstration de recherche non commerciale. Sa valeur se joue dans
les collaborations scientifiques et dans la méthode, pas dans la vente d'un logiciel.

## Ce qu'il reste à vérifier avant un échange extérieur

- Le taux actuel de fond d'œil chez les diabétiques en France (le chiffre de 61 % date de 2014).
- Le délai d'accès au dermatologue : le chiffre officiel (DREES, 61 jours) porte sur 2017.
- Les performances des produits viennent de leurs études pivots ou de communiqués d'entreprise,
  pas d'évaluations indépendantes.
- L'état de la proposition de modification de la règle 11 du MDR.
