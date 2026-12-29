# Note de synthèse : arbitrage de la 3e indication (J90)

**Décision du 29 décembre 2026 : le glaucome est retenu comme troisième indication, en
démonstration de modularité locale, sans résultat clinique.** Le texte ci-dessous est l'historique.

**Brouillon du 26 novembre 2026**, état des demandes d'accès mis à jour le 30 novembre ;
décisions du tuteur des 2 et 3 décembre ajoutées ; état du 7 décembre (nouvelles demandes,
glaucome dans l'outil). Synthèse J90 : [NOTE_SYNTHESE_J90.md](NOTE_SYNTHESE_J90.md). Le
tuteur a validé les trois critères d'arbitrage le 26 novembre. La décision revient au tuteur
à J90 (30 janvier 2027).

## Critères (validés par le tuteur le 26 novembre)

1. **Accès aux données** : données disponibles ou accordées, avec une licence compatible avec
   l'usage prévu, dans des délais compatibles avec J90.
2. **Modèle figé adapté** : un modèle de fondation existant couvre la modalité, comme pour
   la rétine (RETFound, Green) et la peau (PanDerm). On n'entraîne pas de nouveau modèle.
3. **Validation externe possible** : une seconde base, indépendante de l'apprentissage **et du
   pré-entraînement du modèle figé**, permet de confirmer le résultat. C'est la leçon de DDR
   pour Green et d'ISIC 2024 pour PanDerm.

## Candidates

| Candidate | 1. Accès aux données | 2. Modèle figé | 3. Validation externe | Différenciation |
|---|---|---|---|---|
| **TSA depuis la rétine** | **Yonsei : refus le 30 nov.** (études TSA et TDAH sur rétinographies) : les participants n'ont pas consenti au transfert de leurs données hors de Corée ; la voie AI-Hub, réservée aux demandeurs coréens, passait par cette équipe. Reste CUHK (ARIA), sollicitée le 18 nov. et relancée le 30, sans réponse | oui : RETFound, Green (fond d'œil) | à établir : dépend des bases obtenues | très forte |
| **Maladie de Fabry (OCT, équipe de Wu Yuan, Université de Pékin)** | collaboration acceptée ; réponse et protocole d'une page envoyés le 30 nov. (OCT de plus de 30 patients ; témoins sains à confirmer) ; données chez le partenaire, rien transféré avant l'accord | oui : modèle de fondation OCT (nouvelle modalité pour le socle) | faible : un seul centre ; à prévoir dans le protocole (découpage par patient, puis cohorte distincte si possible) | forte (maladie rare) |
| **Glaucome sur fond d'œil** | oui : AIROGS Lite (CC BY-NC-ND 4.0) et PAPILA (CC BY 4.0) sur le poste, ODIR déjà utilisée | oui : RETFound (Green a vu une partie d'AIROGS en pré-entraînement) | **faite le 27 nov.** : ODIR, AUROC 0,849 [0,818 ; 0,880], critère atteint ; PAPILA, 0,828 [0,770 ; 0,886], critère secondaire non atteint ; seuil non transposable à PAPILA. **8 déc. : HYGD 0,764 [0,711 ; 0,813] et Chákṣu 0,650 [0,604 ; 0,694], critère non atteint** ; tête v2 sans gain. Critère atteint sur une base sur quatre | faible (sujet très étudié) ; extension directe du socle rétine ; **dans l'outil depuis le 7 déc.** (`predict.py --glaucoma`, démonstration locale) |
| ~~Pré-éclampsie (OCTA, Zenodo)~~ | base sur le poste, mais **sans images** : seulement des mesures (vitesses, densités vasculaires) | non applicable | – | écartée : un modèle d'image n'a rien à y apprendre |
| **Pré-éclampsie (cohortes avec rétinographies)** | demandes envoyées le 7 déc. : Retina-PE (8 616 grossesses), Visionary AI (Columbia/NYU), PROMPT (Sun Yat-sen, relancé le 30 nov.) ; aucune accordée. Preeclampsia Foundation (8 déc.) : pas d'images de rétine, oriente vers une équipe du King's College London et une équipe d'Arizona State University, écrits le 9 déc. ; Arizona répond le 9 que son projet porte sur la santé bucco-dentaire, sans rétine (piste fermée) ; NIH DASH en migration, recontactera | oui : RETFound, Green | possible si deux cohortes sont obtenues | forte |
| **Anémie (fond d'œil + hémoglobine)** | demandes envoyées le 7 déc. : Nuri / Chungnam (39 036 images), PUMCH et SNUH (relancés), AI-READI ; aucune accordée | oui : RETFound, Green | possible si deux cohortes sont obtenues | forte |

## Lecture provisoire

- **Le glaucome est la seule candidate avec des données et une tête branchée**, mais sa
  validation externe est faible : critère atteint sur ODIR seulement, pas sur PAPILA, HYGD ni
  Chákṣu (mise à jour du 9 décembre ; [`plans/glaucome.md`](plans/glaucome.md),
  [`plans/glaucome_v2.md`](plans/glaucome_v2.md)). Il est présenté comme une démonstration de
  modularité technique, pas comme une généralisation externe robuste. C'est aussi la candidate
  la moins différenciante, et sa tête n'est pas publiable tant que la clause ND d'AIROGS n'est
  pas tranchée.
- **Fabry** est la plus avancée parmi les pistes différenciantes : l'équipe a accepté. Tout
  dépend de la date de réception des données et de la possibilité d'une validation externe.
- **TSA** : Yonsei a refusé le 30 novembre (données sans consentement au transfert hors de
  Corée), ce qui ferme aussi la voie AI-Hub. Il ne reste que CUHK (ARIA), sans réponse.

## Décision du tuteur (26 novembre 2026)

- **Collaborations (Fabry, TSA) : on attend.** Aucune date butoir n'est fixée pour l'instant.
  L'envoi Fabry reste prévu début décembre (fait le 30 novembre).
- **Glaucome** : la piste qui ne dépend de personne est préparée. Son plan,
  [`plans/glaucome.md`](plans/glaucome.md), a été validé tel quel par le tuteur le 27 novembre,
  avant tout calcul. Il montrerait
  l'ajout d'une tête sur le socle rétine. Sa différenciation est faible, et la note J90 le
  dira clairement.
- Le choix final de la 3e indication reste à faire à J90.

## Décisions du tuteur (2 et 3 décembre 2026)

- **Date butoir (2 déc.)** : les collaborations en attente (Fabry, CUHK, Sun Yat-sen) ont
  jusqu'au **15 décembre** pour donner une 3e indication. Sans données accordées à cette
  date, la note d'arbitrage est rédigée pour J90.
- **Candidate principale de la note (3 déc.)** : sans réponse au 15 décembre, la note
  présente le **glaucome** comme candidate principale, avec ses limites : seuil non
  transposable à PAPILA (sensibilité 0,29), critère secondaire non atteint, tête non publiable
  tant que la clause ND d'AIROGS n'est pas tranchée, différenciation faible. Les pistes en
  attente y figurent comme suites possibles.
- Le choix final reste celui du tuteur à J90.

## État au 7 décembre 2026

- 17 demandes et 3 relances envoyées, à partir de la cartographie des données du tuteur
  (rétine et diabète, anémie, prééclampsie, Marfan, démence). Réponses du jour : AlzEye
  refuse pour l'instant, VASCERN (Marfan) a transmis aux responsables du registre ; Yonsei
  avait refusé le 30 novembre.
- **Glaucome dans l'outil** (7 déc.) : `predict.py --glaucoma` sert la tête du 27 novembre
  par le registre, sans modifier le code d'inférence ; démonstration locale (tête non distribuée).
- Priorité décidée le 7 décembre : les réponses qui servent la 3e indication avant J90.

## État au 8 décembre 2026

- **ADNI (démence)** : un étudiant en master est éligible, mais le dictionnaire de données
  public ne contient aucune variable d'imagerie de la rétine (« fundus », « retina »,
  « optical coherence ») : la base ne sert pas au socle rétine.
- **NDA (TSA, TDAH)** : la demande doit venir d'un encadrant permanent de l'université ; aucune
  collection avec images de rétine confirmée par l'équipe.
- **DASH (prééclampsie)** : plateforme en migration, réouverture annoncée pour début décembre ;
  l'équipe recontactera les demandeurs.
- **Duke/UNC (Alzheimer, OCT et OCTA)** : première adresse inexistante, demande renvoyée le
  8 décembre au centre de recherche et à l'équipe d'imagerie de la rétine.
- Aucune donnée accordée à ce jour.
- **Glaucome, second site (HYGD, 747 images)** : AUROC 0,764 [0,711 ; 0,813], critère non
  atteint. Le seuil se recale (sensibilité 0,87 sur PAPILA, 0,90 sur HYGD), au prix d'une
  spécificité de 0,44 et 0,36. Le glaucome reste la seule candidate avec des données, mais sa
  preuve externe est plus faible qu'au 27 novembre : critère atteint sur ODIR seulement.
  Pour la suite : premier palier à 0,75 (borne basse de l'AUROC), fixé après lecture, donc
  indicatif seulement ; le critère reste 0,80.
- **Glaucome, tête v2 sur quatre bases, testée sur Chákṣu (Inde, 1 345 images)** : AUROC 0,650
  [0,612 ; 0,695], palier non atteint, aucun gain sur la v1 (0,650 aussi) ; la v1 reste en place
  ([plan et résultat](plans/glaucome_v2.md)). Le glaucome est donc présenté comme une
  **démonstration de modularité technique**, pas comme une généralisation externe robuste
  (décision du 9 décembre). Plus d'essai d'amélioration sur les bases déjà consultées ; reprise
  avec un jeu de test indépendant jamais lu et un plan figé avant calcul.

## État au 10 décembre 2026

- **Marfan (OCTA, Université Semmelweis, Budapest)** : l'équipe est ouverte à une
  collaboration de long terme, à condition de rencontrer aussi le directeur du département
  du master, de rédiger une nouvelle autorisation éthique et un accord de partage de données.
  D'après elle, un partage international, même anonymisé, prend **au moins un an et demi**.
  La piste ne peut donc pas fournir de données avant J90 ; elle figurera parmi les suites
  possibles. Réponse à l'équipe à décider par Marc.
- **Prééclampsie, Arizona State University** : projet sur la santé bucco-dentaire, sans
  rétine ; piste fermée (réponse du 9 décembre).
- **EyePACS** : pas d'autres données que celles de Kaggle ; piste fermée (réponse du
  8 décembre).
- Toujours sans réponse : Fabry, CUHK, Sun Yat-sen, King's College London, DASH.
  Aucune donnée accordée à ce jour.

## Décision du 11 décembre 2026

On a décidé de retenir le **glaucome** comme 3e indication sans attendre le 15 décembre, aucune
donnée n'étant accordée. Il est présenté comme une démonstration de modularité technique
([note J90, section 5](NOTE_SYNTHESE_J90.md)). Les demandes en attente restent ouvertes : si
l'une aboutit avant J90, le choix sera réexaminé. Confirmation finale à J90.

**Marfan (Semmelweis)** : proposition déclinée le 11 décembre, en gardant le contact ; un partage
d'au moins un an et demi dépasse la durée du master.

## Ce qui reste à faire

- Marc : attendre les réponses de CUHK, Sun Yat-sen (relancées le 30 nov.), du King's College London, de
  DASH et de l'équipe Fabry (accord de collaboration, témoins sains). La demande KIDS et PROMPT
  (Sun Yat-sen) porte sur les maladies rénales et la pré-éclampsie, pas sur le TSA.
- Avant tout calcul sur une candidate : un plan validé par le tuteur, comme pour les autres
  analyses.
