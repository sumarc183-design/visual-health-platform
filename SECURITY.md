# Sécurité et données sensibles

Pour signaler une faille de sécurité, une donnée personnelle ou de santé publiée par erreur dans ce
dépôt, ou une image dont la diffusion pose problème, **n'ouvrez pas de ticket public** : écrivez à
Marc Su, Marc.Su@etu.univ-paris1.fr, avec le chemin du fichier ou le commit concerné.

Une réponse est donnée sous sept jours. Un fichier signalé est retiré de la branche principale dès
la confirmation, et le signalement est noté dans le [CHANGELOG](CHANGELOG.md) sans reprendre la
donnée.

Ce dépôt ne doit contenir aucune image de patient hors des bases publiques citées
([DROITS_DONNEES.md](docs/DROITS_DONNEES.md)). Ce projet de recherche n'est pas un dispositif
médical : il ne doit pas servir à décider d'une prise en charge.

## Exploitation locale

- Réserver la démo à un poste contrôlé et à son adresse de boucle locale. Ne pas l’exposer
  à Internet ou à un réseau partagé. Utiliser uniquement des fichiers de provenance connue.
- Placer les clichés, identifiants pseudonymes, exports, cartes, recalages et sauvegardes
  `.previous` dans un espace protégé hors dépôt. Limiter les accès et documenter la durée
  de conservation et l’effacement. Un fichier ignoré par Git reste présent sur le disque.
- Vérifier la version, les dépendances et les empreintes des fichiers avant une recette.
  Consigner les incidents sans reproduire les données dans les journaux ou les tickets.
  Pour une publication accidentelle, examiner aussi les anciennes versions et copies.
- La page de démo envoie une politique de sécurité du contenu (aucune ressource extérieure,
  seuls ses propres scripts), refuse d'être intégrée dans une autre page et n'accepte que les
  requêtes adressées à `127.0.0.1` ou `localhost`.

## Dépendances

- Pillow 13.0.0, dernière version publiée au 29 décembre 2026, a une faille connue sans
  correctif (GHSA-rr9w-vmjp-9cg9, CVE-2026-137940). Elle touche `ImageMath`, que ce projet
  n'appelle pas. Passer à la version corrigée dès sa sortie.
