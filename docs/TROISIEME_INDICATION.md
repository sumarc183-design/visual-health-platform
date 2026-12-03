# Note de synthèse : arbitrage de la 3e indication (J90)

**Brouillon du 26 novembre 2026**, état des demandes d'accès mis à jour le 30 novembre ;
décisions du tuteur des 2 et 3 décembre ajoutées. Le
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
| **Glaucome sur fond d'œil** | oui : AIROGS Lite (CC BY-NC-ND 4.0) et PAPILA (CC BY 4.0) sur le poste, ODIR déjà utilisée | oui : RETFound (Green a vu une partie d'AIROGS en pré-entraînement) | **faite le 27 nov.** : ODIR, AUROC 0,849 [0,818 ; 0,880], critère atteint ; PAPILA, 0,828 [0,770 ; 0,886], critère secondaire non atteint ; seuil non transposable à PAPILA | faible (sujet très étudié) ; extension directe du socle rétine |
| ~~Pré-éclampsie (OCTA, Zenodo)~~ | base sur le poste, mais **sans images** : seulement des mesures (vitesses, densités vasculaires) | non applicable | – | écartée : un modèle d'image n'a rien à y apprendre |

## Lecture provisoire

- **Le glaucome est la seule candidate qui remplit les trois critères** (27 nov. : critère
  principal atteint sur ODIR, voir [`plans/glaucome.md`](plans/glaucome.md)). C'est aussi la
  moins différenciante, et deux limites restent : seuil non transposable à PAPILA, tête
  non publiable tant que la clause ND d'AIROGS n'est pas tranchée.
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

## Ce qui reste à faire

- Marc : attendre les réponses de CUHK et Sun Yat-sen (relancées le 30 nov.) et du
  Dr Zhou pour Fabry (accord de collaboration, témoins sains). La demande KIDS et PROMPT
  (Sun Yat-sen) porte sur les maladies rénales et la pré-éclampsie, pas sur le TSA.
- Avant tout calcul sur une candidate : un plan validé par le tuteur, comme pour les autres
  analyses.
