# Plan : glaucome sur fond d'œil, tête ajoutée au socle rétine (piste J90)

**Statut : proposé le 26 novembre 2026, validé tel quel par le tuteur le 27 novembre 2026,
avant tout calcul.** Aucun embedding ni aucun score de glaucome n'a été calculé à la
validation. Les prérequis ci-dessous sont vérifiés et notés avant le premier calcul.

## Pourquoi

C'est la seule piste de 3e indication qui ne dépend d'aucune collaboration (voir
[`TROISIEME_INDICATION.md`](../TROISIEME_INDICATION.md)). Elle montre l'ajout d'une tête au
socle rétine en suivant `docs/MODULARITE.md`, sans toucher au modèle figé. Le sujet est
très étudié : l'intérêt est la démonstration du socle, pas la nouveauté.

## Données

| Rôle | Base | Contenu | Remarque |
|---|---|---|---|
| Apprentissage et validation | AIROGS lite (sur le poste) | 15 000 fonds d'œil, « glaucome à adresser » oui ou non | images issues d'EyePACS |
| Confirmation externe principale | ODIR-5K, classe G, étiquettes **par œil** | Chine, autre appareil | déjà sur le poste ; étiquettes par œil reconstruites |
| Confirmation externe secondaire | PAPILA | Espagne, glaucome confirmé cliniquement | à télécharger, licence à vérifier |

## Prérequis, vérifiés avant tout calcul

Ce sont les leçons de DDR pour Green et d'ISIC 2024 pour PanDerm.

- **Modèle figé : RETFound.** Green est écarté pour ce plan, parce qu'il a vu une partie
  d'AIROGS et tout ODIR en pré-entraînement.
- **Recouvrement avec le pré-entraînement de RETFound** : ce pré-entraînement contient Kaggle
  EyePACS, et AIROGS vient aussi d'EyePACS. Ce recouvrement ne gêne pas l'apprentissage, mais
  il interdit de se servir d'AIROGS comme preuve. On vérifie aussi qu'ODIR et PAPILA n'en
  font pas partie, d'après l'article. Sinon, la base concernée ne compte pas comme
  confirmation.
- **Licences** : AIROGS et PAPILA, notées dans `docs/DROITS_DONNEES.md` avant tout
  téléchargement ou calcul.
- **Doublons** : contrôle de quasi-doublons entre AIROGS et chaque base de confirmation, comme
  pour la peau.

## Méthode (fixée)

- Tête linéaire (`fit_head`, graine 42) sur les embeddings RETFound `crop-mask`.
- AIROGS est découpé en 80 % pour l'apprentissage et 20 % pour la validation. AIROGS lite n'a
  pas d'identifiant patient : le découpage se fait par image, et c'est une réserve.
- Seuil « sensibilité » (cible 0,90), choisi sur la validation AIROGS et appliqué tel quel
  aux bases de confirmation.

## Critères (fixés)

- **Principal, sur ODIR (classe G, par œil)** : la borne basse de l'IC à 95 % de l'AUROC est
  au moins de 0,80. Le bootstrap est apparié par patient : 1 000 tirages, graine 42.
- **Secondaire, sur PAPILA** : même règle, rapportée sans conclure si la base a moins de
  30 glaucomes.
- Sensibilité et spécificité au seuil choisi, rapportées sans critère.

## Conséquence prévue

- **Critère principal atteint** : la tête est enregistrée dans `heads/` avec son contrat,
  ajoutée au registre comme « sur demande », sans option dédiée dans `predict.py`. Elle
  alimente la note J90.
- **Critère non atteint** : le résultat est écrit tel quel dans la note J90. Rien n'est servi.
- Dans les deux cas, aucun réglage n'est fait après lecture des bases de confirmation.

## Réserves

- Le « glaucome à adresser » d'AIROGS, le « G » d'ODIR et le diagnostic de PAPILA ne sont
  pas la même définition. L'écart sera décrit, pas corrigé.
- ODIR a déjà été lu pour la baseline à 8 classes. La classe G n'a jamais servi de
  confirmation pour une tête apprise sur AIROGS.

## Exécution prévue (après validation)

Sur CPU :
- `scripts/extract_embeddings.py` pour AIROGS ;
- un script `scripts/glaucoma_head.py`, qui écrit `results/glaucoma_head.json` (totaux
  seulement) ;
- un test sur données synthétiques.

Passage unique.
