#!/usr/bin/env python3
"""
comparar_versoes.py – Confere que as colunas de uma versão antiga não mudaram numa versão nova.

Lê o resumo_geral.csv das duas pastas (ou .tlproj), casa as linhas por "arquivo" e, para cada coluna
numérica que existe nas duas, mostra a maior diferença absoluta. Colunas de tempo, memória, versão e
receita são ignoradas. Sai com código 1 se alguma coluna antiga mudou ou se faltar algum arquivo.

    python tools/comparar_versoes.py dados/Resultados_v3.5 dados/Resultados_v3.6 [--cols MPD SL5_Sa SL5_Sdr_pct]
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

IGNORAR = {"versao_script", "receita_hash", "pico_memoria_processo_gb", "caminho"}


def ler(p: str) -> pd.DataFrame:
    p = Path(p)
    if p.suffix == ".tlproj":
        with zipfile.ZipFile(p) as z:
            return pd.read_csv(io.BytesIO(z.read("resumo_geral.csv")))
    return pd.read_csv(p / "resumo_geral.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("antiga")
    ap.add_argument("nova")
    ap.add_argument("--cols", nargs="*", help="só estas colunas (padrão: todas as numéricas em comum)")
    a = ap.parse_args()
    old, new = ler(a.antiga).set_index("arquivo"), ler(a.nova).set_index("arquivo")
    falta = sorted(set(old.index) - set(new.index))
    comuns = sorted(set(old.index) & set(new.index))
    cols = a.cols or [c for c in old.columns if c in new.columns and c not in IGNORAR and not c.endswith("_s")
                      and pd.api.types.is_numeric_dtype(old[c]) and not pd.api.types.is_bool_dtype(old[c])]
    o, n = old.loc[comuns, cols].astype(float), new.loc[comuns, cols].astype(float)
    mudou = []
    for c in cols:
        d = (n[c] - o[c]).abs()
        nan_dif = int((o[c].isna() != n[c].isna()).sum())
        mx = float(np.nanmax(d.to_numpy())) if d.notna().any() else 0.0
        if mx != 0.0 or nan_dif:
            mudou.append((c, mx, nan_dif))
    print(f"{len(comuns)} arquivo(s) em comum, {len(cols)} coluna(s) comparada(s)")
    for c in (a.cols or []):
        print(f"  {c}: diferença máxima {float(np.nanmax((n[c] - o[c]).abs().to_numpy())):.3g}")
    novas = [c for c in new.columns if c not in old.columns]
    print(f"{len(novas)} coluna(s) nova(s): {', '.join(novas)}")
    if falta:
        print(f"FALTAM na nova: {', '.join(falta)}")
    if mudou:
        print("MUDARAM:")
        for c, mx, nd in mudou:
            print(f"  {c}: diferença máxima {mx:.3g}, NaN diferente em {nd}")
    else:
        print("OK: nenhuma coluna antiga mudou (diferença 0).")
    sys.exit(1 if mudou or falta else 0)


if __name__ == "__main__":
    main()
