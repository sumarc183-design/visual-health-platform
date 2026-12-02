# Plan : déclaration obligatoire de la dermoscopie dans `predict.py --skin`

**Statut : proposé le 2 décembre 2026, validé par le tuteur le 2 décembre 2026, avant toute modification de
`predict.py`.** Suite du [périmètre peau](perimetre_peau.md) (dermoscopie seulement, accepté
le 2 décembre) et du [plan du routeur](routeur_photos_peau.md). Aucun calcul de performance :
c'est un changement de comportement de l'outil, vérifié par des tests.

## Pourquoi

Le périmètre peau est limité à la dermoscopie. Aujourd'hui, `predict.py --skin` accepte
n'importe quelle image de peau : l'utilisateur déclare « peau », pas « dermoscopie », et le
routeur de modalité ne sait pas faire la différence (SLICE-3D, 12 novembre : 91 % des photos
sans dermatoscope envoyées à la dermoscopie ; mesure sur PAD-UFES-20, MILK10k et DDI du
2 décembre : voir le plan du routeur). Une photo prise au téléphone sans dermatoscope
recevrait donc un score de la tête de dermoscopie, sans prévenir, alors que ce score n'est
pas validé sur ces photos (AUROC « cancer » 0,594 sur PAD-UFES-20, 0,583 sur DDI).

Seul l'utilisateur sait s'il a utilisé un dermatoscope : il doit le déclarer.

## Proposition

1. **`--skin` exige une déclaration explicite** du type d'image : nouvelle option
   `--dermoscopie` (« image prise avec un dermatoscope »). Sans elle, `predict.py --skin`
   refuse de prédire et affiche le message ci-dessous. Aucun score n'est produit.
2. **Message de refus** (à valider) :
   > « Le modèle de peau n'est validé que sur des images de dermoscopie (dermatoscope, y
   > compris fixé au téléphone). Sur des photos ordinaires, ses résultats ne sont pas
   > fiables. Si l'image a été prise avec un dermatoscope, relancez avec `--dermoscopie`. »
3. **Le routeur reste en avertissement** (décision du 12 novembre inchangée) : il continue de
   signaler une image qui ne ressemble ni à une dermoscopie ni à une photo de peau (fond
   d'œil, autre). Si la mesure du 2 décembre atteignait au contraire son critère, ce plan
   serait remplacé par un refus fondé sur le routeur (second plan prévu par le plan du
   routeur).
4. **Sortie** : la déclaration est enregistrée dans le JSON de sortie
   (`"declared_image_type": "dermoscopie"`), pour la traçabilité.
5. **Rien d'autre ne change** : même tête, même seuil figé (0,0612 pour le mélanome), mêmes
   scores. La docstring de `predict.py` est corrigée au passage : elle dit encore que PanDerm
   « n'a pas été mesurée sur photos de smartphone » (mesurée le 30 novembre : 0,594) et que
   le routeur « ne sait pas faire ce tri » sans citer la mesure.

## Vérification (fixée avant modification)

- Test : `--skin` sans `--dermoscopie` → refus, code de sortie non nul, aucun score écrit.
- Test : `--dermoscopie` sans `--skin` → erreur d'usage.
- Test : avec `--skin --dermoscopie`, les scores des 5 images du contrôle de la chaîne peau
  sont identiques à ceux d'avant le changement (même tolérance que le contrôle archivé,
  3×10⁻⁶).
- Documentation : README, `docs/MODEL_CARD.md`, `docs/DERMATOLOGIE.md` et
  `docs/PILOTE_PARTENAIRE.md` mentionnent l'option et la raison.

## Limites déclarées à l'avance

- Une déclaration se contourne : un utilisateur peut cocher `--dermoscopie` sur une photo
  ordinaire. Le refus par défaut rend l'erreur moins probable, pas impossible ; dans un
  pilote, le site partenaire fournit le dermatoscope et la procédure.
- Les appels existants de `--skin` (`demo.py`, `scripts/socle_check.py`,
  `scripts/confidence_band.py`, `docs/guide/prediction.md`) devront ajouter l'option
  (changement incompatible, noté dans le CHANGELOG).
