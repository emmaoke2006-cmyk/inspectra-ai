# Limites de DefectAI (version CNN)

Ce document recense les limites observées lors des expériences et des tests.
Les chiffres proviennent d'exécutions réelles (`results/metrics/`).

## 1. Périmètre

- Trois catégories de MVTec AD : Bottle, Zipper, Cable. Les douze autres
  n'ont pas été évaluées.
- Deux backbones dans l'application (ResNet18, EfficientNetV2-S).
  ConvNeXt-Tiny n'est présent que dans l'étude comparative.
- Les autres domaines (routes, bâtiments, agriculture, vidéo) sont des
  perspectives. Ils n'ont pas été développés.

## 2. Nature de la méthode

PatchCore mesure un **écart par rapport à l'apparence normale apprise**. Il ne
reconnaît pas des défauts au sens humain. Il ne dit pas de quel type de défaut
il s'agit. Le résultat est une aide à la décision, pas un verdict.

## 3. Sensibilité aux conditions de prise de vue

Observée lors d'un test sur une image de fermeture éclair extérieure à
MVTec AD (fond blanc, fermeture brune à dents dorées, en diagonale) :
- score de 4,71 pour un seuil de 1,16 (+306 %), statut « anomalie probable » ;
- carte d'anomalie rouge sur presque toute l'image, y compris le fond ;
- cette carte n'est pas une localisation : l'image est hors du domaine appris.

Un test précédent, avec une image de Bottle convertie en niveaux de gris, a
fait passer le score de 14,31 à 22,62 (EfficientNetV2-S), c'est-à-dire de
« normal » à « anomalie probable ». Le système n'est donc utilisable que dans
des conditions proches du dataset (même produit, éclairage, cadrage, couleur).
Il ne vérifie pas que la catégorie choisie correspond à l'image importée.

## 4. Seuil de décision instable

Le seuil est le 95e percentile des scores de 21 à 24 images normales de
calibration. Avec si peu d'images, il dépend de deux ou trois valeurs : un test
synthétique a montré que deux scores extrêmes suffisent à faire passer le seuil
de 1,19 à 2,00. Les 5 % ne sont pas une garantie de taux de fausses alertes.

Taux observés sur le test (jamais utilisé pour régler le seuil) :
- Bottle : 2/20 (ResNet18), 0/20 (EfficientNetV2-S) ;
- Zipper : 3/32 (ResNet18), 6/32 (EfficientNetV2-S) ;
- Cable : 1/58 (ResNet18), 0/58 (EfficientNetV2-S).

Détections manquées : Zipper/ResNet18 2/119, Cable/ResNet18 8/92,
Cable/EfficientNetV2-S 5/92. Avec 20 à 58 images normales, un « 0 » signifie
« aucune fausse alerte observée », pas « jamais ».

Les seuils sont propres à chaque couple (catégorie, backbone) : les échelles de
score de ResNet18 et d'EfficientNetV2-S ne sont pas comparables.

## 5. Localisation

Les cartes localisent bien les grands défauts (Bottle, `broken_large`), mais
moins bien les petits défauts ou les défauts « logiques » :
- Zipper/EfficientNetV2-S, `broken_teeth` : détection correcte, mais carte
  diffuse, sans foyer net sur les deux zones du masque ;
- Cable, `cable_swap` : détecté par ResNet18 avec une marge de +7 %, mais le
  foyer de la carte n'est pas sur la zone du masque ; manqué par
  EfficientNetV2-S sur l'exemple testé (score à -4 % du seuil) ;
- Cable, `poke_insulation` : détection correcte (+9 %), localisation imprécise.

L'échelle des couleurs (rouge = 2 × seuil) est un choix d'affichage. Elle ne
change ni le score ni le statut.

## 6. Évaluation

- Une seule exécution par configuration, pas de répétition : les écarts de
  quelques millièmes d'AUROC ne sont pas démontrés significatifs.
- Entre 10 et 22 images par type de défaut : les AUROC par défaut sont
  indicatifs.
- Bottle est la catégorie la plus facile : l'AUROC image y vaut 1,0 pour les
  trois backbones, ce qui ne les départage pas.
- Les banques de l'application utilisent 90 % des images normales (10 %
  réservés à la calibration), séparation fixée par une graine. La liste des
  images de calibration est enregistrée dans `meta.json`.

## 7. Temps et mémoire

- Les temps d'inférence varient d'une exécution à l'autre (ResNet18 sur Cable :
  1230 ms au benchmark, 2571 ms à l'évaluation de l'application). Ils donnent un
  ordre de grandeur, propre à un portable Intel Core i7-10610U.
- Une mesure de 215 188 ms par image (EfficientNetV2-S, Cable) a été écartée,
  probablement à cause d'une mise en veille ou d'un blocage système, puis
  refaite (842 ms). Les AUROC et les seuils étaient identiques.
- La RAM relevée est celle du processus entier et n'est pas isolée par modèle.
- Un test de calcul d'une image prend environ 0,6 à 1,4 s : acceptable pour une
  analyse image par image, pas pour un flux vidéo.

## 8. Interface

- Un message d'erreur lisible s'affiche pour un fichier vide ou corrompu.
- Le résultat disparaît si l'on modifie un paramètre après l'analyse (il faut
  recliquer sur « Analyser »).
- L'interface n'affiche pas d'avertissement pour les images très éloignées du
  référentiel : choix volontaire, faute d'expérience suffisante pour fixer un
  second seuil.