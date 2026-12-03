"""Genera los CSV de prueba con el mismo formato que los datos reales.

Escribe `train.csv`, `val.csv` y `test.csv` (columnas `id`, `reference`, `input`,
`label`) llamando a `plagio.dummy.write_dummy`. Las oraciones imitan descripciones
cortas tipo SNLI: las copias son paráfrasis y las no copias mezclan oraciones
distintas, con un 5 % de etiquetas invertidas. Sirve para comprobar que el
pipeline corre; las métricas que salgan de estos datos no significan nada.

`--n` es el total de pares. El reparto es el acordado: 80/20 estratificado y, de
ese 80 %, un 10 % para validación (train 72 %, val 8 %, test 20 %).

`--out` es relativo al directorio de trabajo, no a `backend/`. Ejecutar desde
`backend/`:

    python scripts/make_dummy_data.py
    python scripts/make_dummy_data.py --out data/dummy --n 3000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plagio.data import describe
from plagio.dummy import write_dummy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Genera train/val/test de prueba en formato Kalka.")
    ap.add_argument("--out", default="data/dummy", help="Directorio de salida, relativo al directorio de trabajo.")
    ap.add_argument("--n", type=int, default=3000, help="Pares en total antes del reparto 72/8/20.")
    args = ap.parse_args()
    splits = write_dummy(args.out, args.n)
    print(describe(splits))
