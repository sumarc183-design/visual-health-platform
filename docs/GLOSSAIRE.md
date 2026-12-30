# Glossaire

Les termes employés dans la documentation de Visual Health, pour un lecteur qui n'est ni
médecin ni spécialiste de l'apprentissage automatique.

## Les images et les maladies

- **Fond d'œil (rétinographie)** : photo du fond de l'œil (rétine, disque optique, vaisseaux),
  prise avec une caméra dédiée, souvent sans dilater la pupille.
- **Rétinopathie diabétique** : atteinte des petits vaisseaux de la rétine due au diabète.
  Dépistée sur fond d'œil ; sans traitement, elle peut faire perdre la vue.
- **Glaucome** : atteinte du nerf optique, souvent liée à une pression de l'œil trop élevée,
  qui réduit le champ de vision sans symptôme au début.
- **Dermoscopie** : photo d'une lésion de la peau prise avec un dermatoscope (loupe éclairée
  posée sur la peau). À distinguer d'une photo clinique ou de smartphone.
- **Mélanome** : cancer de la peau issu des cellules pigmentaires, le plus grave des cancers
  cutanés courants.
- **OCT, OCTA** : imagerie en coupe de la rétine (tomographie par cohérence optique) et sa
  version qui montre les vaisseaux (angiographie).
- **Image non gradable** : image que les experts n'ont pas pu interpréter (floue, mal
  éclairée, mal cadrée).

## Les modèles

- **Modèle de fondation** : grand modèle appris sur des centaines de milliers d'images, qui
  transforme une image en une liste de nombres (sa **représentation**). RETFound et
  RETFound-Green pour la rétine, PanDerm pour la peau.
- **Modèle figé** : modèle utilisé tel quel, sans réapprentissage. Visual Health n'entraîne
  aucun modèle de fondation ; seul K1, un réseau classique de taille moyenne, est réappris.
- **K1** : réseau classique (ConvNeXt-Tiny) dont tous les poids ont été réappris sur des photos
  publiques de fond d'œil ; dépistage de la rétinopathie servi depuis le 29 décembre 2026.
- **V** : modèle de dépistage précédent (RETFound-Green figé et tête linéaire), gardé comme
  référence et disponible sur demande.
- **G** : RETFound-Green entièrement réappris (23-24 décembre 2026), essayé et non retenu.
- **Tête linéaire** : petit classifieur appris sur les représentations ; une sortie par
  maladie. Elle s'apprend en quelques secondes sur un ordinateur portable.
- **Pré-entraînement** : apprentissage initial du modèle de fondation. Une base qui en a fait
  partie ne peut pas servir à le valider (c'est le cas de DDR pour RETFound-Green).
- **Routeur de modalité** : contrôle qui vérifie que l'image est bien du type attendu (fond
  d'œil ou dermoscopie) avant de l'analyser.
- **Carte d'occlusion** : carte qui montre quelles zones de l'image font le plus varier le
  score, en masquant l'image morceau par morceau.

## Les mesures de performance

- **Sensibilité** : part des malades que l'outil repère. 0,90 = 9 malades sur 10.
- **Spécificité** : part des non-malades que l'outil laisse passer sans alerte. 0,45 = plus
  d'une fausse alerte pour deux personnes saines.
- **Fausse alerte** : un non-malade signalé à tort. **Cas manqué** : un malade non signalé.
- **Seuil de décision** : valeur du score au-dessus de laquelle l'outil signale une image. Un
  seuil bas manque moins de malades mais donne plus de fausses alertes.
- **AUROC** : mesure de 0,5 (hasard) à 1 (parfait) de la capacité à classer les malades
  au-dessus des non-malades, tous seuils confondus. Elle ne dit pas comment se comporte un
  seuil précis.
- **Calibration (ECE)** : écart entre le score affiché et la fréquence réelle de la maladie.
  Un score mal calibré ne se lit pas comme une probabilité.
- **Intervalle de confiance (IC) à 95 %** : fourchette de valeurs compatibles avec les
  données. Plus il y a de cas, plus il est étroit.
- **Zone « à revoir »** : scores de mélanome proches du seuil, signalés pour une relecture par
  un professionnel.

## La méthode

- **J30, J60, J90** : les trois jalons du projet, démarré le 1er novembre 2026 : socle
  (1er décembre), localisation (31 décembre), modularité démontrée (30 janvier 2027). Détail
  dans la [feuille de route](ROADMAP.md).
- **Base d'apprentissage / de validation / de test** : images servant à apprendre la tête, à
  choisir le seuil, puis à mesurer la performance. Une image ne sert qu'à un seul rôle.
- **Validation externe** : mesure sur une base d'un autre pays, hôpital ou appareil, jamais
  vue pendant l'apprentissage. C'est elle qui dit si le résultat se généralise.
- **Statut de preuve** : chaque résultat en a un. *Développement* : a servi à choisir un modèle
  ou un seuil. *Test interne* : partie réservée de la même base. *Externe exposé* : autre base,
  mais vue par le modèle figé pendant son pré-entraînement ou lors de réglages antérieurs.
  *Externe indépendant* : autre base, dont on a vérifié qu'aucun modèle ne l'a vue. *Adaptation
  locale* : seuil ou recalage appris sur une partie d'un site, mesuré sur ses autres patients.
  *Exploratoire* : mesure ou sous-groupe choisi après avoir vu les données, sans valeur de preuve.
- **Recalage par site** : correction du score, apprise sur des patients annotés d'un site, pour
  qu'il se lise comme une probabilité sur ce site. La décision (au-dessus ou en dessous du seuil)
  ne change pas.
- **Plan fixé avant calcul** : la question, le critère de réussite et la méthode sont écrits
  et validés avant de voir le moindre résultat. Le calcul est fait une seule
  fois (**passage unique**) et n'est pas réglé après coup.
- **Bootstrap par patient** : on retire au hasard des patients, des milliers de fois, pour
  obtenir l'IC. Les deux yeux d'une même personne restent ensemble.
- **Quasi-doublons** : images presque identiques (même photo recadrée, recompressée). Elles
  sont regroupées avant le découpage, sinon le test contient des images déjà vues.
- **Sous-groupe** : partie de la population (âge, sexe, teint de peau) sur laquelle on vérifie
  que la performance ne baisse pas.
- **Relecture en aveugle** : un médecin juge des images sans connaître le score du modèle ni
  le diagnostic.
- **Licence non commerciale (CC BY-NC)** : autorise la recherche et l'enseignement, pas la
  vente ni l'usage dans un produit payant sans accord des auteurs. Pour ce projet, cet accord
  a été obtenu le 23 décembre 2026.
