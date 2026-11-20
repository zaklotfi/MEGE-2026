#!/usr/bin/env bash
# Teste toute la chaîne (étapes 2, 3, 4, 8 A, nettoyage, classification) sur un FAUX dataset.
# Travaille dans une copie temporaire : ne touche ni à data/ ni à problemes.md du dépôt réel.
set -e
RACINE="$(cd "$(dirname "$0")/.." && pwd)"
T="$(mktemp -d)"
cp -r "$RACINE/src" "$RACINE/tests" "$RACINE/notebooks" "$T/"
mkdir -p "$T/data/raw/manuel" "$T/data/interim" "$T/data/final" "$T/docs"
printf '| Date | Qui | Étape | Actif / variable | Problème | Décision |\n|---|---|---|---|---|---|\n' > "$T/problemes.md"
cd "$T"
python -c "from tests.faux_dataset import ecrire_raw; ecrire_raw()"
python -m src.etape2_prix construire
python -m src.etape3_marche
python -c "from src.etape4_entreprises import construire; construire()"
python -c "from tests.faux_dataset import assembler_faux; assembler_faux()"
python -m tests.test_modelisation
echo "CHAINE OK (copie temporaire : $T)"
