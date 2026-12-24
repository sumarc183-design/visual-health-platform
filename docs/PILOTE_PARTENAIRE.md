# Visual Health — dossier de lancement d’un pilote partenaire

> **Note du 23 décembre 2026.** Ce dossier date du 30 novembre et propose un pilote sur la qualité
> des clichés. Depuis, la [note J90](NOTE_SYNTHESE_J90.md) (section 6) propose aussi un pilote
> rétrospectif sur le dépistage : vérifier puis recaler le seuil sur les images d'un site partenaire,
> avec l'outil de recalage livré le 22 décembre. Le pilote à proposer en premier reste à choisir ;
> les deux propositions sont gardées telles quelles d'ici là.

30 novembre 2026 · Proposition interne. Les coûts, volumes et critères ci-dessous sont des hypothèses de travail à valider avec le site. Voir la [fiche partenaire](PARTNERS.md) et le [contexte marché](CONTEXTE.md).

## Le premier produit à tester

Proposer à un service de rétine **une évaluation rétrospective de la qualité des clichés de fond d’œil**. Comparer la lecture habituelle et le contrôle flou/résolution du projet au détecteur appris, sur les appareils du site. Les résultats sont restitués sous forme agrégée et restent hors du parcours de soins. La question du partenaire est concrète : combien de clichés difficiles à lire l’alerte repère-t-elle, combien d’alertes inutiles ajoute-t-elle et que coûterait leur traitement ?

Prioriser ce périmètre sur une proposition multi-indications. La HAS décrit déjà un parcours de lecture différée de rétinographies. Le concurrent immédiat, pour ce pilote, est le contrôle qualité existant du site. Les produits de dépistage comme EyeArt et l’étude OphtAI constituent des comparateurs de contexte pour une trajectoire ultérieure. Les documents cités ne permettent pas une comparaison directe de performances. [Parcours HAS](https://www.has-sante.fr/jcms/p_3636176/fr/parcours-de-soins-du-patient-adulte-vivant-avec-un-diabete-de-type-2-guide) · [EyeArt, FDA](https://www.accessdata.fda.gov/cdrh_docs/pdf22/K223357.pdf) · [Étude OphtAI, AP-HP](https://www.aphp.fr/registre-des-essais-cliniques/validation-des-performances-diagnostiques-du-logiciel-ophtai-pour-le)

## Qui contacter et avec quelle demande

| Priorité | Interlocuteur | Demande |
|---|---|---|
| 1 | Référent médical ou coordination OPHDIAT, via une introduction du tuteur | 20 minutes sur les reprises de clichés, les appareils utilisés et l’existence d’un historique des images difficiles à lire. [Réseau AP-HP](https://reseau-ophdiat.aphp.fr/nos-sites-de-depistage-ophdiat/) (site injoignable le 24 déc. 2026), [présentation du réseau, SFE 2023](https://www.sfendocrino.org/wp-content/uploads/2023/10/13_Pascale_MASSIN_p177a182.pdf) |
| 2 | Un autre site du réseau équipé différemment | Entretien de comparaison. En cas d’intérêt, identifier une possibilité de confirmation sur un deuxième appareil. |
| 3 | Promoteur ou unité de recherche du site retenu, puis DPO et DSI | Définir le cadre, les responsabilités et la faisabilité d’une exécution sur site, avant tout accès aux données. |

Le référent médical porte la question. Orthoptistes et lecteurs décrivent le travail réel. Un responsable de service ou de recherche décide du temps et du budget. Confirmer ces rôles en entretien. L’offre au partenaire comprend un protocole, un bilan par appareil et une restitution des erreurs. Lui demander d’abord des **volumes agrégés**, la définition d’un cliché non gradable et la disponibilité de lecteurs. Aucun fichier patient n’est demandé au premier contact.

## Périmètre et décision à la fin du pilote

- **Entrées.** Clichés rétrospectifs consécutifs sur une période fixée, appareil, statut de gradabilité, référence de lecture et identifiant d’étude pour regrouper les clichés d’un examen. Estimer le volume après avoir mesuré la fréquence des cas non gradables. Un jeu enrichi peut aider à étudier les erreurs, mais le taux d’alertes et la charge se mesurent sur la série consécutive.
- **Comparaison.** Geler modèle, seuil, comparateur actuel et plan avant calcul. Mesurer par examen les non-gradables repérés et les alertes sur examens gradables, avec intervalles d’incertitude et analyse par appareil. Mesurer séparément la charge de lecture et les reprises déjà observées. Les reprises évitées restent une hypothèse dans une étude rétrospective.
- **Décision.** Se mettre d’accord sur le gain minimal de détection et le nombre maximal d’alertes supplémentaires que le site peut absorber pour 100 examens. Poursuivre si les deux conditions sont remplies et si un responsable et un budget sont identifiés. Sinon, documenter la cause et décider avec le site s’il faut arrêter ou changer de périmètre.
- **Livrables.** Carte du parcours, rapport agrégé avec incertitudes, revue d’erreurs par appareil et décision écrite. Avant traitement, consigner les accès, la conservation, les possibilités de restitution et les droits sur les résultats et le code avec les institutions.

## Finance et marché accessible

| Poste du pilote | Hypothèse de calcul | Coût économique |
|---|---:|---:|
| Analyse et intégration | 6 jours × 450 € | 2 700 € |
| Relecture clinique | 8 h × 120 € | 960 € |
| Coordination, données et DSI | 1,5 jour × 500 € | 750 € |
| Provision | 20 % des postes ci-dessus | 882 € |
| **Total indicatif** | Temps valorisé, hors dépenses supplémentaires à chiffrer | **5 292 €** |

Ce budget valorise le temps. Le décaissement dépend des apports en nature et des coûts réellement engagés. Il ne constitue ni un devis ni un prix de vente. Chiffrer séparément toute revue juridique, installation spécifique ou annotation additionnelle. Première piste de financement : temps de recherche apporté par le site et l’équipe académique. Étudier les aides seulement après avoir identifié le porteur juridique et vérifié l’éligibilité. [Bourse French Tech, Bpifrance](https://www.bpifrance.fr/catalogue-offres/bourse-french-tech)

**Marché de départ :** sites ayant déjà un rétinographe, une lecture organisée et une mesure exploitable des reprises. Dimensionner de bas en haut : sites accessibles × examens annuels par site × part compatible × taux d’adoption. Commencer avec les volumes des trois premiers entretiens. À titre illustratif, 3 sites × 3 000 examens × 60 % donnent 5 400 examens compatibles par an, avant adoption. Ce scénario n’est ni une estimation du marché français ni une prévision de revenus.

**Test économique :** sur 1 000 examens, 30 reprises évitées à 25 € représenteraient 750 €. À 100 alertes revues pendant 3 minutes à 60 €/h, la charge supplémentaire serait de 300 €, soit une valeur brute de 450 € avant support, intégration et licence. Dans cet exemple, il faut éviter au moins 12 reprises pour couvrir la seule relecture. Demander au site ses propres coûts et volumes. Si le bénéfice revient à un acteur différent de celui qui paie, le préciser avant de discuter d’un prix.

**Trajectoire commerciale distincte.** Tester qui paierait et pour quel résultat avant de choisir abonnement par site ou tarification à l’examen. Vérifier les droits sur modèles, poids, données et code, ainsi que la qualification réglementaire fondée sur la destination envisagée. Le prototype actuel est présenté comme un projet de recherche. [Guide européen sur les logiciels de dispositifs médicaux](https://health.ec.europa.eu/system/files/2025-06/mdcg_2019_11_en.pdf)

## Marketing et prochaines étapes

Message : « Nous cherchons un service partenaire pour mesurer, sur ses appareils, si un contrôle des clichés de fond d’œil repère davantage d’images difficiles à lire sans surcharger l’équipe. »

1. **Semaine 1.** Obtenir une introduction et préparer une démonstration courte sur images dont l’usage est autorisé. Montrer une vraie alerte et une fausse alerte.
2. **Semaines 2–3.** Viser cinq entretiens avec lecteurs, orthoptistes, coordination et recherche. Demander : « Quand avez-vous dû reprendre un cliché pour la dernière fois ? », « Qui en supporte le coût ? », « Quel niveau d’alertes rendrait l’outil inutilisable ? » Consigner les faits, les objections et la personne qui décide.
3. **Semaine 4.** Viser un site avec référent identifié, volumes agrégés disponibles et accord de principe sur le protocole. Préparer ensuite la convention et le budget recalculé. Si les reprises sont rares ou peu coûteuses, réexaminer la proposition avant d’ajouter une fonctionnalité.

### Brouillon de prise de contact

**Objet : échange sur la qualité des rétinographies en lecture différée**

Bonjour,

Je travaille sur Visual Health, un projet de recherche en analyse d’images médicales. Je voudrais comprendre comment votre équipe détecte les clichés de fond d’œil difficiles à lire, à quel moment ils sont repris et quelle charge cela représente.

Auriez-vous 20 minutes pour en parler ? Si la question est pertinente pour votre service, je pourrai vous proposer un protocole rétrospectif comparant un détecteur expérimental à votre contrôle habituel. Pour ce premier échange, votre retour sur l’organisation suffit, sans partage de données.

Bien cordialement,
Marc Su
