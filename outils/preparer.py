#!/usr/bin/env python3
"""Prépare la page publique du jeu à partir d'une version livrée.

Usage : python3 outils/preparer.py <dossier du jeu>

Le dossier contient index.html, credits.txt, textures/ et modeles/. Le jeu lui-même n'est pas
modifié : seul l'en-tête de la page change, pour l'ouverture en plein écran depuis l'écran d'accueil.
"""
import re
import shutil
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
ENTETE = """<meta name="description" content="Épingle, un jeu de conduite 3D jouable au téléphone et au clavier.">
<meta name="theme-color" content="#15212b">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="manifest.webmanifest">
<link rel="apple-touch-icon" href="icones/icone-180.png">
<link rel="icon" type="image/png" href="icones/icone-192.png">"""


def main():
    source = Path(sys.argv[1])
    page = (source / "index.html").read_text(encoding="utf-8")

    page = re.sub(r'<meta name="claude:[^>]*>\n?', "", page)
    page, n = re.subn(r'<link rel="icon"[^>]*>', lambda _: ENTETE, page, count=1)
    if n != 1:
        sys.exit("En-tête inattendu : balise <link rel=\"icon\"> introuvable.")
    for attendu in ("viewport-fit=cover", 'name="apple-mobile-web-app-capable"', "creativecommons.org/licenses/by/4.0"):
        if attendu not in page:
            sys.exit(f"Absent de la page : {attendu}")

    for dossier in ("textures", "modeles"):
        shutil.rmtree(RACINE / dossier, ignore_errors=True)
        shutil.copytree(source / dossier, RACINE / dossier, copy_function=shutil.copyfile)
    shutil.copyfile(source / "credits.txt", RACINE / "credits.txt")
    (RACINE / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
