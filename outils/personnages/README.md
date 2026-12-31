# Fabriquer les personnages

Corps, vêtements, visages et cheveux viennent de [MakeHuman](https://static.makehumancommunity.org/), sous licence CC0, lus dans le paquet npm `ara3d-data` 1.4.0.
Ces scripts les mettent dans la pose du squelette du jeu, les allègent et écrivent `modeles/personnages.bin`, `textures/visages.webp` et `textures/tissus.webp`.

1. Déplier `ara3d-data` dans `/tmp/mh/ara3d-data/package`, copier ce dossier dans `/tmp/mh/w`, y installer `meshoptimizer@1.3.0` (npm), et `numpy`, `scipy`, `Pillow` (Python).
2. `V=1 bash refaire.sh` : `pieces.py` (tête et visages), `tout.py` (vêtements, plis, peau, cheveux), `chapeaux.cjs` (coiffes, sac), `sortir.py` (assemblage et images), `alleger.mjs` (trois niveaux de détail).
3. Copier les trois fichiers dans `modeles/` et `textures/`.

Les téléphones gardent ces fichiers pour toujours : si leur contenu change, il faut **changer leur nom** dans `index.html` (chargement et liste de l'avance).
