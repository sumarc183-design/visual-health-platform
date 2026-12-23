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
  En 2025, **73,1 %** des patients diabétiques suivis par un médecin traitant avaient eu un
  examen du fond d'œil (ou une rétinographie) dans les deux ans, contre 72,2 % en 2024
  (indicateur de la rémunération sur objectifs des médecins, [Assurance maladie](https://www.ameli.fr/medecin/actualites/rosp-dernier-bilan-avant-la-transition-vers-le-volet-prevention-du-forfait-medecin-traitant)) :
  environ un patient sur quatre n'est pas examiné dans les délais.

### Mélanome

- **En France** : près de 17 900 nouveaux cas de mélanome cutané en 2023 ; le nombre annuel
  de cas a été multiplié par 5,4 chez l'homme et par 3,4 chez la femme depuis 1990
  ([Santé publique France](https://www.santepubliquefrance.fr/cancers-de-la-peau/donnees)).
- **Accès au dermatologue** : en 2025, délai médian de **32 jours** pour un rendez-vous en
  ville, de 7 jours en Savoie à 90 jours dans l'Aisne (étude Doctolib et Fondation
  Jean-Jaurès sur les praticiens libéraux qui utilisent Doctolib, [franceinfo](https://www.franceinfo.fr/sante/avec-32-a-42-jours-d-attente-les-rendez-vous-en-dermatologie-et-cardiologie-restent-les-plus-longs-a-obtenir-selon-une-etude_8011949.html)).
  La DREES donnait 61 jours en moyenne en 2017, avec une autre méthode
  ([Previssima](https://www.previssima.fr/actualite/acces-aux-soins-il-faut-en-moyenne-2-jours-pour-voir-un-generaliste-et-52-pour-consulter-un-ophtalmologiste.html)).

## Les acteurs existants

| Produit | Usage | Statut | Performances annoncées |
|---|---|---|---|
| LumineticsCore (ex-IDx-DR), Digital Diagnostics | rétinopathie diabétique, sans lecture par un médecin | autorisé par la FDA en 2018 (De Novo), le premier de ce type ([communiqué](https://www.digitaldiagnostics.com/fda-permits-marketing-of-lumineticscore-formerly-known-as-idx-dr-for-automated-detection-of-diabetic-retinopathy-in-primary-care/)) | sensibilité 87 %, spécificité 90 % (étude pivot) |
| EyeArt, Eyenuk | rétinopathie diabétique, autonome | autorisé par la FDA après IDx-DR ([AAO](https://aao.org/headline/autonomous-diabetic-retinopathy-screening-system-g)) | sensibilité 96 %, spécificité 88 % (chiffres repris par l'AAO ; la comparaison du projet utilise ceux de l'étude publiée, par œil : 95,5 % et 85,0 %, [plan](plans/comparaison_existant.md)) |
| AEYE-DS, AEYE Health | rétinopathie diabétique, caméra portable | autorisé par la FDA en 2022 (caméra de table) puis en avril 2024 (caméra portable) ([Ophthalmology Times](https://www.ophthalmologytimes.com/view/aeye-health-receives-fda-clearance-for-first-ever-fully-autonomous-ai-for-portable-dr-screening)) | sensibilité 92 %, spécificité 94 % (communiqué) ; remboursé aux États-Unis (code CPT 92229) |
| OphtAI, Evolucare et ADCIS (France) | rétinopathie, glaucome, DMLA chez le diabétique | marqué CE en 2019, puis selon le règlement MDR en décembre 2025 ([Evolucare](https://www.evolucare.com/en/?p=25555471)) | appris sur plus de 80 000 images OPHDIAT (AP-HP) ; étude prospective en cours |
| DermaSensor | cancers de la peau, en médecine générale | autorisé par la FDA en janvier 2024, premier de ce type ([STAT](https://www.statnews.com/2024/01/17/fda-ai-skin-cancer-medical-device-dermasensor/)) | sensibilité 95,5 % sur 224 lésions à haut risque ; pas un critère de diagnostic à lui seul |

**Évaluations indépendantes** : sur des images réelles de deux hôpitaux américains, sept
algorithmes de cinq entreprises ont donné des performances très différentes, la plupart pas
meilleures que les lecteurs humains ([Lee et al., *Diabetes Care*, 2021](https://pubmed.ncbi.nlm.nih.gov/33402366/)).
Dans une comparaison indépendante, IDx-DR avait une sensibilité de 99,3 % mais une spécificité
de 68,9 % ([étude IDx-DR et RetCAD](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11724818/)).
Les chiffres des études pivots ne se retrouvent donc pas toujours sur d'autres images, ce qui
rejoint le constat du projet sur les seuils.

**Ce que cela veut dire pour Visual Health** : le dépistage de la rétinopathie par IA est un
marché déjà occupé par des produits autorisés, avec des spécificités de 88 à 94 %. Celle de
Visual Health est de 0,41 à 0,48 par image (0,58 par patient sur DeepDRiD) : **le projet n'est
pas un concurrent de ces produits** et ne cherche pas à l'être.

## Cadre réglementaire

- **Dispositif médical (Europe)** : un logiciel qui fournit des informations utilisées pour
  des décisions de diagnostic relève au moins de la classe IIa (règle 11 du règlement
  2017/745, MDR), et de la classe IIb ou III si une erreur peut entraîner une dégradation
  grave ou irréversible ; un logiciel de détection du cancer peut ainsi être classé III
  (règlement (UE) 2017/745, annexe VIII, règle 11, et guide MDCG 2019-11). Il faut alors un organisme notifié et une évaluation clinique.
- **Révision en cours** : la Commission a proposé le 16 décembre 2025 une révision ciblée du
  MDR (COM(2025) 1023), où un logiciel partirait de la classe I et monterait selon la gravité
  de la situation clinique. En octobre 2026, le texte était encore discuté au Parlement
  (rapport de la commission SANT de juillet 2026) et le Conseil n'avait pas de position
  commune ; il n'est pas en vigueur ([état d'octobre 2026](https://www.deemedconsulting.com/insights/2026-10-05-eu-mdr-ivdr-targeted-revision-proposal-status)).
  Un logiciel cliniquement utile resterait probablement en classe IIa.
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

Revérifié le 30 novembre 2026 : taux de fond d'œil (2025), délai dermatologue (2025),
évaluations indépendantes des produits, état de la révision du MDR. Restent :

- Le délai dermatologue de 2025 ne couvre que les praticiens libéraux inscrits sur Doctolib.
- Les performances d'AEYE-DS et de DermaSensor viennent encore de communiqués ou d'études des
  fabricants.
- L'issue de la révision du MDR, attendue au plus tôt fin 2026.
