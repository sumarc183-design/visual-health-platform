# Protocole : relecture par un dermatologue (zone « à revoir » et limites d'usage)

**Statut : principe accordé par le tuteur le 26 novembre 2026 (une vingtaine de cas, avant
J90).** Relecture **descriptive**, sans critère de réussite. Elle ne modifie aucun modèle
ni aucun seuil.

## Pourquoi

Les messages destinés aux médecins pour la peau n'ont jamais été relus par un dermatologue :
l'avertissement « score proche du seuil, à revoir » (`--skin --review-band`) et la limite
d'usage (moins fiable pour le mélanome chez les 40 ans ou moins et sur peau plus foncée ;
non évaluée sur peau très foncée). Pour la rétine, la relecture de l'ophtalmologiste avait
conduit à réécrire le message de qualité.

## Échantillon (fixé, graine 42)

MILK10k, images de dermoscopie (base externe), tête servie P et seuil du mélanome :

| Groupe | Effectif | Tirage |
|---|---|---|
| A : dans la zone « à revoir » | 10 (5 mélanomes, 5 autres) | au hasard parmi les lésions dont la distance au seuil est sous la largeur servie (k = 10 %) |
| B : hors zone | 10 (5 mélanomes, 5 autres) | au hasard parmi les autres lésions |

**Stratification ajoutée le 26 novembre au soir, avant tout envoi.** Un premier tirage sans
strate ne contenait aucun mélanome (0 sur 10 dans chaque groupe, alors que la zone en compte
41 sur 336 et le reste 409 sur 4 904). La question 2 aurait alors perdu son objet. Ce premier
tirage n'a été montré à personne, et seul son nombre de mélanomes a été regardé. Il a été
remplacé par le tirage stratifié ci-dessus, avec la même graine.

- **En aveugle** : les 20 cas sont mélangés et numérotés de 01 à 20. Le relecteur ne voit ni
  le groupe, ni le score, ni le diagnostic. Le fichier de correspondance reste chez Marc.
  (Leçon de la relecture rétine : le nom des fichiers y donnait la catégorie et le score.)
- Aucune donnée de patient n'est montrée en dehors de l'image (pas d'âge, de sexe ni de site).

## Questions

Pour chaque cas :

1. **Sur cette image seule, pourriez-vous conclure sans autre avis ni examen ?** (oui / non)
2. **Faut-il écarter un mélanome** (exérèse, biopsie ou surveillance rapprochée) ? (oui / non)

Une fois les 20 cas relus, sans retour en arrière :

3. **Message de l'avertissement** : « Mélanome : score proche du seuil, à revoir par un
   professionnel. La décision affichée ne change pas. » Est-il compréhensible et adapté ?
   Que changeriez-vous ?
4. **Limite d'usage** : « moins fiable pour le mélanome chez les patients de 40 ans ou moins
   et sur peau plus foncée ; non évaluée sur peau très foncée ». La formulation est-elle
   adaptée ? Manque-t-il une limite ?

## Lecture des réponses (descriptive)

- Part de « non » à la question 1 dans le groupe A et dans le groupe B, avec un IC de Wilson.
  On s'attend à plus de « non » dans A si la zone repère bien les cas difficiles, mais avec
  10 cas par groupe ce n'est qu'une indication.
- Question 2 comparée au diagnostic de la base (mélanome ou non), rapportée telle quelle.
- Questions 3 et 4 : la formulation des messages est révisée si le dermatologue le juge utile,
  comme pour la rétine.

## Provenance

- Un seul lecteur. Ses réponses sont publiées telles quelles, sous le nom de rôle
  « dermatologue relecteur ».
- Si la saisie a été faite avec une aide, on demande d'abord une confirmation écrite que les
  réponses sont son propre jugement. Le fichier reçu et la confirmation restent dans
  `prive/`, jamais publiés.

## Préparation

`scripts/skin_review_sample.py` tire l'échantillon et prépare dans `reports/skin_review/`
(non versionné) les 20 images numérotées, la fiche à remplir et une notice avec
l'attribution des images (MILK10k, CC BY-NC). La correspondance est écrite à part, dans
`reports/skin_review_cle.csv` (non versionné, à ne pas envoyer).
