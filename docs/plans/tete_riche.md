# Plan : une tête plus riche sur le socle figé, pour réduire les fausses alertes (piste B)

**Statut : plan du 22 décembre 2026, écrit et commité avant tout calcul.** Piste B de la
[proposition](fausses_alertes.md), retenue le 22 décembre ; la piste C (viser la rétinopathie à
adresser) n'est pas poursuivie.

## Pourquoi

Sur Jichi, le dépistage servi (V, tête linéaire sur RETFound-Green figé) classe moins bien qu'un
modèle classique appris sur **les mêmes images** (AUROC 0,803 contre 0,906, [résultat](valeur_ajoutee.md)) :
37,9 fausses alertes pour 100 examens à sensibilité 0,90, contre 22,2. Les données ne sont donc pas
seules en cause. Question : **une tête non linéaire, sur les mêmes représentations figées et les mêmes
images, réduit-elle les fausses alertes à sensibilité égale ?** Le socle commun aux trois indications
reste inchangé.

## Ce qui est comparé

- **V** : tête servie (`heads/dr_screening_green_head.pt`), inchangée.
- **B1** : petit réseau sur les représentations Green 392 px en cache, appris sur **exactement les
  mêmes images que V** (RFMiD « train » et la partie « apprentissage » d'EyePACS, coupée par patient
  comme pour V). Une couche cachée, activation GELU, dropout, AdamW, lots de 64, au plus 100 époques,
  graine 42.

**Réglages choisis avant de voir une base externe, sur la seule validation EyePACS** (998 images,
la même que pour le seuil de V) : couche cachée de 256 ou 1 024, dropout 0,2 ou 0,5, taux 1e-3 ou
3e-4, soit 8 réglages, chacun avec 3 graines (0, 1, 2) ; époque retenue par l'AUROC de validation.
Le réglage gardé est celui de meilleure AUROC moyenne ; B1 est alors réappris avec la graine 42.
**Seuil** : comme pour V, sensibilité 0,90 sur cette validation.

## Étape 1 : développement, sur les bases déjà lues (exploratoire)

Messidor-2, DeepDRiD, IDRiD, FDR26 et la moitié « test » de Jichi ont déjà été lues : leurs
chiffres orientent la suite, **ils ne prouvent rien**. Par image : AUROC de V et de B1, et fausses
alertes pour 100 images à sensibilité 0,90 (seuil lu sur chaque base, même méthode pour les deux).

**Règle pour passer à l'étape 2, fixée maintenant** : gain moyen d'AUROC de B1 sur V d'au moins
**+0,02** sur les cinq bases. Sinon, B1 s'arrête là, le résultat négatif est publié, et la suite
(adaptation légère de Green, sur Kaggle) demandera un nouveau plan.

## Étape 2 : preuve, sur BRSET seulement

BRSET n'a jamais été lue. B1, figé par l'empreinte de ses poids et son seuil, y est évalué une seule
fois, avec V, sur les mêmes patients ([plan BRSET](brset.md), ajout daté du 22 décembre). Par
patient (moyenne par œil, puis maximum des deux yeux), « toute rétinopathie » :

- **Critère principal** : spécificité à sensibilité 0,90 (seuil lu sur BRSET pour chacun, même
  méthode), **B1 − V ≥ +0,10, borne basse de l'IC à 95 % > 0** (bootstrap apparié sur les patients,
  1 000 tirages, graine 42).
- **Condition d'usage** : au seuil de B1 choisi sur EyePACS, borne basse de la sensibilité ≥ 0,80,
  le critère du dépistage servi.

| Résultat | Conséquence |
|---|---|
| Les deux atteints | B1 remplace V comme tête de dépistage, après accord ; nouveau seuil publié |
| Critère principal seul | B1 n'est pas servi tel quel : son seuil doit être adapté au site |
| Critère principal non atteint | V reste servi ; résultat publié |

## Ce que ce plan ne montrera pas

- Aucune comparaison directe aux systèmes autorisés.
- Un gain sur BRSET ne vaudra que pour BRSET (Brésil) ; d'autres sites resteront à vérifier.
- Les images d'apprentissage sont celles de V : la contrainte de licence d'EyePACS reste entière
  ([droits](../DROITS_DONNEES.md)).

## Exécution

1. Commit de ce plan, avec l'ajout daté au plan BRSET.
2. Script `scripts/tete_riche.py` et tests sur données fictives, commités avant le calcul.
3. Étape 1 sur le PC (représentations déjà en cache, quelques minutes), résultat publié tel quel.
4. Étape 2 seulement si la règle est remplie et l'accès à BRSET obtenu.
