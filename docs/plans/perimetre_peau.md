# Proposition : périmètre de la peau limité à la dermoscopie

**Statut : proposition du 1er décembre 2026, à décider avec le tuteur au point du
2 décembre.** Ce n'est pas un plan d'expérience : aucun calcul.

## Constat (passages uniques du 30 novembre au 1er décembre)

| Type d'image | Meilleur résultat sur une base jamais vue | Source |
|---|---|---|
| **Dermoscopie** | AUROC mélanome **0,947** [0,930 ; 0,962] (DERM12345, Turquie) | [DERMATOLOGIE.md](../DERMATOLOGIE.md) |
| Photos de smartphone | 0,594 (tête P), 0,734 (tête multi-sources) | [photos cliniques](photos_cliniques.md), [multi-sources](tete_photo_multisources.md) |
| Photos cliniques | 0,583 (tête P), 0,641 (mono-source), 0,608 à 0,731 (multi-sources) | idem, [tête photo](tete_photo.md) |
| Peau très foncée (photos) | 0,51 à 0,57 en phototype V-VI | idem |

Sur photos, aucune tête n'atteint les critères fixés, et le seuil ne se transpose pas d'une
source à l'autre (sensibilité visée 0,90, obtenue entre 0,23 et 0,91 selon la source).

## Proposition

1. **Le produit peau se limite à la dermoscopie.** Une photo de téléphone sans dermatoscope
   devrait être refusée ou signalée comme hors périmètre. Attention : le routeur de
   modalité n'a **jamais été testé sur des photos de peau prises au téléphone** (réserve
   écrite dans `scripts/train_modality_router_v2.py`). Les photos de PAD-UFES-20, MILK10k et
   DDI, déjà sur le poste, permettraient de mesurer s'il les distingue de la dermoscopie ;
   cela demanderait un plan.
2. **Matériel** : un dermatoscope qui se fixe sur un téléphone coûte de quelques dizaines à
   quelques centaines d'euros ; c'est l'appareil que le site partenaire utiliserait.
3. **Peau très foncée en dermoscopie** : non évaluée faute de base publique ; à mesurer avec
   les images d'un partenaire avant tout usage (voir `docs/PILOTE_PARTENAIRE.md`).
4. **Photos** : reprises seulement avec une nouvelle source de données (partenaire, base
   publique jamais vue avec des cancers confirmés), et un nouveau plan.

## Pourquoi

- C'est le seul périmètre où le modèle est validé hors de ses données d'apprentissage.
- Continuer à régler des têtes photo sur les bases déjà vues donnerait des chiffres qui ne
  diraient plus rien d'un nouveau site.

## Ce qui reste à décider

- Accord du tuteur sur ce périmètre.
- Comportement de `predict.py --skin` sur une photo non dermoscopique : avertissement (actuel)
  ou refus.
