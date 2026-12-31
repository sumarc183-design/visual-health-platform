# Contexte : besoin, acteurs, cadre et positionnement

*Sources lues le 30 novembre 2026. Les chiffres viennent des sources citées, pas du projet ;
les communiqués d'entreprise sont signalés comme tels. Il ne contient aucune projection de
chiffre d'affaires.*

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
marché déjà occupé par des produits autorisés, avec des spécificités publiées de 85 à 94 %. Celle de
Visual Health, au seuil fixé d'avance sur les mêmes bases externes, va de 0,51 à 0,78 par image avec V
et de 0,56 à 0,83 avec K1, servi depuis le 29 décembre 2026 (plus basse avec K1 qu'avec V au Paraguay ;
par patient avec K1 : 0,63 sur Jichi, 0,41 sur Messidor-2 et 0,32 sur DeepDRiD avec la règle à deux yeux) : **le projet n'est pas un concurrent de ces produits** et ne cherche pas à l'être.

## Cadre réglementaire

La proposition actuelle porte sur une analyse rétrospective avec restitution agrégée.
Avant toute offre, documenter sa finalité et examiner les usages réels avec les personnes
compétentes. Pour une aide au dépistage ou à l’orientation, faire qualifier le logiciel,
puis déterminer sa classe au regard de la destination et des conséquences possibles
d’une erreur. Aucun classement de Visual Health n’a été établi.

Vérifier le parcours applicable, notamment les preuves cliniques, la gestion des risques,
le système qualité, la surveillance et le marquage CE, ainsi que les obligations liées
aux données et à l’IA. Voir le [règlement (UE) 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj)
(articles 5, 10, 20, 52 et 61, annexe VIII règle 11) et le
[guide MDCG 2019-11 rév. 1](https://health.ec.europa.eu/system/files/2025-06/mdcg_2019_11_en.pdf).
Faire vérifier les textes applicables à la date et dans le pays de déploiement.

## Positionnement

### Ce que le projet apporte

- [Évaluation rétrospective](PILOTE_K1.md) d’un modèle classique réentraîné et de modèles
  de fondation figés, avec plans d’analyse, contrôle des doublons et intervalles de confiance.
- Mesure de l’effet d’un changement de seuil sur les fausses alertes et les cas manqués.
- Un socle commun pour le fond d’œil et la dermoscopie. Le [glaucome](TROISIEME_INDICATION.md)
  illustre localement l’ajout d’une indication.

### Publics visés

| Public | Ce qui l'intéresse | Document |
|---|---|---|
| Équipes cliniques et de recherche (partenaires) | évaluer une IA sur leurs images, publier | [PARTNERS.md](PARTNERS.md) (anglais) |
| Sites qui veulent adapter l'outil | données à fournir, coût, résultat obtenu | [ADAPTATION_SITE.md](ADAPTATION_SITE.md) |
| Encadrants, jury, lecteurs non spécialistes | comprendre les résultats et leurs limites | [GLOSSAIRE.md](GLOSSAIRE.md), README |

### Ce qui bloquerait une version commerciale

- Fixer la conservation des données pour le mode de prestation envisagé.
- Qualifier l’usage et documenter la conformité applicable.
- Mesurer la performance par patient sur un site indépendant et convenir de critères
  d’acceptation. Les comparaisons indirectes à des produits sur d’autres populations
  ne démontrent ni équivalence ni bénéfice clinique.

## Ce qu'il reste à vérifier avant un échange extérieur

Revérifié le 30 novembre 2026 : taux de fond d'œil (2025), délai dermatologue (2025),
évaluations indépendantes des produits, état de la révision du MDR. Restent :

- Le délai dermatologue de 2025 ne couvre que les praticiens libéraux inscrits sur Doctolib.
- Les performances d'AEYE-DS et de DermaSensor viennent encore de communiqués ou d'études des
  fabricants.
- L'issue de la révision du MDR, attendue au plus tôt fin 2026.
