# Plan : le routeur reconnaît-il une photo de peau qui n'est pas une dermoscopie ?

**Statut : proposé le 2 décembre 2026 ; validé par le tuteur au point du 2 décembre
(question 2), avant tout calcul.** Script : `scripts/routeur_photos_peau.py`, commité avant
le calcul ; passage unique.

**Précision du 2 décembre, avant calcul** : la phrase « jamais testé sur ces photos »
ci-dessous est inexacte. Le routeur a été testé le 12 novembre sur 6 294 recadrages de
photos du corps entier de SLICE-3D (ISIC 2024, caméra 3D en cabinet, sans dermatoscope ;
`scripts/modality_router_skin_photo_stress.py`) : le routeur servi en envoie **91 %
[90,6 ; 92,0] à la dermoscopie**, aucune au fond d'œil. La conclusion d'alors : le type de
photo doit rester déclaré. Ce plan reste utile, car SLICE-3D n'était ni de vraies photos de
téléphone ni des photos cliniques ; mais **un échec du critère est attendu**. Erreur vue par
le tuteur ; critère et méthode inchangés.

## Pourquoi

La [proposition de périmètre](perimetre_peau.md) limite la peau à la dermoscopie : sur photos
cliniques et de smartphone, aucune tête n'atteint ses critères. Pour que l'outil applique ce
périmètre, il doit reconnaître une photo de peau ordinaire. Le routeur de modalité
(`heads/modality_router_v2.pt`, DINOv2-B figé et tête linéaire, classes fond d'œil,
dermoscopie, type non reconnu) n'a **jamais été testé sur ces photos** (réserve écrite dans
`scripts/train_modality_router_v2.py`). Question : quelle part de ces photos le routeur
envoie-t-il à la tête de dermoscopie ?

## Données (toutes sur le poste, aucune demande d'accès)

| Source | Photos | Type |
|---|---|---|
| PAD-UFES-20 | 2 298 | smartphone, Brésil |
| MILK10k | 5 240 | photos cliniques en gros plan |
| DDI | 656 | photos cliniques, États-Unis, tous phototypes |
| Contrôle : ISIC 2019, test | 500 tirées au hasard (graine 0) | dermoscopie |

Aucune de ces photos n'a servi à apprendre le routeur (ISIC : images de test, groupes
disjoints de l'apprentissage, comme le 10 novembre).

## Méthode (fixée avant calcul)

1. Représentations DINOv2-B de chaque photo, avec le prétraitement du routeur (petit côté 256,
   recadrage central 224) ; environ 40 minutes de calcul.
2. Routeur servi appliqué tel quel, seuil de confiance 0,9 (en dessous : « type non
   reconnu »), sans réglage.
3. Par source : part envoyée à la dermoscopie, au fond d'œil et à « type non reconnu », IC à
   95 % par bootstrap sur les groupes (patient pour PAD-UFES-20, lésion pour MILK10k, image
   pour DDI ; 1 000 tirages, graine 42). DDI : aussi par phototype, descriptif.

## Critère (fixé avant calcul)

Le routeur est jugé **capable de faire respecter le périmètre** si, **pour chacune des trois
sources de photos**, la borne haute de l'IC de la part envoyée à la dermoscopie est au plus
**10 %**, et si le contrôle ISIC garde un rappel de la dermoscopie d'au moins 0,95.

## Conséquences prévues

- **Critère atteint** : un second plan (court) fera passer `predict.py --skin` d'un simple
  avertissement à un refus quand le routeur ne voit pas de dermoscopie, avec le message à
  valider.
- **Critère non atteint** : le routeur confond photos et dermoscopie ; l'outil ne peut pas
  appliquer le périmètre seul. Pistes, chacune avec un nouveau plan : une classe « photo de
  peau » apprise sur une partie de ces photos et testée sur une autre source, ou une
  déclaration obligatoire du type d'image par l'utilisateur.
- Aucune image n'est versionnée ; seuls des totaux sont publiés.

## Biais et limites déclarés à l'avance

- Certaines photos cliniques très rapprochées peuvent ressembler à de la dermoscopie : un
  routeur « parfait » n'est pas attendu, d'où une borne à 10 %.
- MILK10k pèse plus que les deux autres sources ; le critère est appliqué source par source.
- Le contrôle ISIC vient de la même archive que l'apprentissage du routeur ; il vérifie
  seulement qu'il n'y a pas de régression.

## Résultat (passage unique du 2 décembre 2026)

Calculé une seule fois le 2 décembre après-midi, juste après le commit du script
(`410909b`). Le rapport note `410909b-dirty` : d'autres fichiers non commités étaient en cours
de modification (déclaration de la dermoscopie dans `predict.py`), le script du routeur était
identique au commit (vérifié avant le lancement). Rapport :
[`results/routeur_photos_peau.json`](../../results/routeur_photos_peau.json).

| Source | Images (groupes) | Vers la dermoscopie [IC 95 %] | « Type non reconnu » | Fond d'œil |
|---|---|---|---|---|
| PAD-UFES-20 | 2 298 (1 373 patients) | **0,993** [0,989 ; 0,996] | 0,007 | 0 |
| MILK10k, photos cliniques | 5 240 (lésions) | **0,996** [0,994 ; 0,997] | 0,004 | 0 |
| DDI | 656 (images) | **0,869** [0,843 ; 0,893] | 0,131 | 0 |
| Contrôle ISIC 2019, dermoscopie | 500 | rappel 0,996 [0,990 ; 1,000] | 0,004 | 0 |

DDI par phototype (descriptif) : I-II 0,942, III-IV 0,876, V-VI 0,787 [0,734 ; 0,845] vers la
dermoscopie.

- **Critère non atteint**, comme attendu après SLICE-3D : le routeur envoie presque toutes
  les photos de peau à la dermoscopie (borne haute exigée ≤ 0,10 ; observé 0,87 à 0,996). Le
  contrôle ISIC est bon (rappel 0,996) : le routeur reconnaît « peau », pas « dermoscopie ».
- **Conséquence prévue** : l'outil ne peut pas appliquer le périmètre seul. La piste
  « déclaration obligatoire du type d'image » est retenue ([plan](declaration_dermoscopie.md),
  validé par le tuteur le 2 décembre). Aucune image ne part au fond d'œil.
