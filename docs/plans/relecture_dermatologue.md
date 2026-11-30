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

## Résultat (lecture du 30 novembre 2026)

Fiche reçue le 30 novembre, saisie avec l'aide d'un outil ; le dermatologue a confirmé par
écrit que les réponses aux questions 1 à 4 sont son propre jugement après relecture des 20
images (fichier reçu et confirmation dans `prive/`, non publiés). Levée d'aveugle et comptes :
`scripts/skin_review_results.py`, `results/skin_review.json`, réponses oui/non publiées telles
quelles dans `results/skin_review_judgments.csv` (sans commentaire ni identifiant d'image).

**Question 1 (conclure sur l'image seule)** : « non » pour les 20 cas, 10/10 dans la zone
« à revoir » comme hors zone (IC de Wilson [0,72 ; 1,00] dans chaque groupe). Le relecteur a
compris « conclure » comme arrêter une décision clinique sans autre information : sur une
image de dermoscopie isolée, il ne conclut jamais. La question ne distingue donc pas la zone
du reste ; on ne peut rien en tirer sur la zone.

**Question 2 (envisager un mélanome dans le bilan)** : « oui » pour 14 cas.

| Diagnostic de la base | Zone « à revoir » (A) | Hors zone (B) | Total |
|---|---|---|---|
| Mélanome | 4 / 5 | 5 / 5 | 9 / 10 |
| Autre lésion | 3 / 5 | 2 / 5 | 5 / 10 |

Le seul mélanome non retenu (cas 09) est dans la zone « à revoir ». Avec 10 cas par groupe,
ce n'est qu'une indication.

**Questions 3 et 4 (formulation)** :
- Message près du seuil : « la décision affichée ne change pas » brouille l'action attendue ;
  mettre l'action en premier et réserver le chiffre de 6 % à la documentation de validation,
  avec son dénominateur et la définition de la zone. Formulation proposée par le relecteur :
  « Relecture nécessaire. Le score du modèle est proche du seuil utilisé pour signaler un
  mélanome. Faites examiner l'image par un professionnel qualifié avant de décider de la
  suite. »
- Limite d'usage : « moins fiable » est trop vague. Préciser pour chaque sous-groupe la
  métrique qui baisse, le groupe de comparaison, l'effectif et l'incertitude ; dire comment la
  teinte de peau a été mesurée ; distinguer une performance plus faible d'une absence
  d'évaluation ; ajouter le type d'image validé (dermoscopie, pas photo standard).

Comme prévu, ces deux textes seront révisés à partir de ces remarques ; la révision est une
étape à part, sans changement de modèle ni de seuil.
