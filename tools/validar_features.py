#!/usr/bin/env python3
"""
validar_features.py – Validação de Spd e Spc (núcleo 3.6.0) em poucos scans.

Para cada LAZ: monta a superfície SL5 exatamente como o núcleo (S 0,05 mm, F plano, L 5 mm, margem de
5 mm), recorta um quadrado central e
  1. grava o recorte em SDF (ISO 25178-71, ASCII "aBCR-1.0", z em µm), que o MountainsMap abre direto;
  2. calcula no MESMO recorte Spd, Spc, S5p, S10z com feature_params do núcleo (para comparar com a
     referência) e o Spc em variantes que mostram de onde vem o valor:
       - S-filter mais largo (0,1 e 0,25 mm) aplicado ao recorte;
       - grade reduzida (média em blocos 2×2 e 4×4: passo 0,022 e 0,044 mm);
       - curvatura por ajuste quadrático numa janela 5×5 (em vez de diferenças de 3 pontos).
Grava validacao_features.csv (uma linha por scan × variante) na pasta de saída.

No MountainsMap: abrir o .sdf SEM filtrar de novo (a superfície já é a SL5) e pedir os parâmetros de
feature com poda de Wolf de 5 % de Sz (Spd, Spc, S5p, S5v, S10z). A vizinhança aqui é de 8 pontos.

    python tools/validar_features.py --input dados/LAZ --output dados/validacao_features \\
        --pattern "*B6*SMA11*MP1*" --pattern "*ISO-A*MP1*" --pattern "*A9*PA08*MP1*" [--lado-mm 25]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import texturelab_batch as tb  # noqa: E402


def sl5_surface(path: str, cfg: dict):
    """SL5 como em chain_areal: fill_nan, S = gauss(0,05), plano, SL = SF − gauss(SF, 5), margem m."""
    Z, dx, meta = tb.read_laz(path)
    Z = tb.fill_nan(Z)
    Ss = tb.gauss(Z, cfg["S_nis_mm"], dx)
    del Z
    SF = tb.remove_plane(Ss, dx)
    del Ss
    SL = tb.gauss(SF, cfg["S_L_macro_mm"], dx)
    np.subtract(SF, SL, out=SL)
    del SF
    m = int(np.ceil(cfg["S_L_macro_mm"] / dx))
    return SL[m:-m, m:-m], dx, meta


def write_sdf(path: Path, S: np.ndarray, dx: float) -> None:
    """ISO 25178-71 / BCR ASCII. Escalas em metros; DataType 7 (double); z gravado em µm (Zscale 1e-6)."""
    ny, nx = S.shape
    stamp = time.strftime("%d%m%Y%H%M")
    head = (f"aBCR-1.0\nManufacID   = TextureLab\nCreateDate  = {stamp}\nModDate     = {stamp}\n"
            f"NumProfiles = {ny}\nNumPoints   = {nx}\nXscale      = {dx * 1e-3:.6e}\nYscale      = {dx * 1e-3:.6e}\n"
            f"Zscale      = 1.0e-6\nZresolution = -1\nCompression = 0\nDataType    = 7\nCheckType   = 0\n*\n")
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(head)
        for row in S.astype(np.float64) * 1000.0:                     # mm -> µm
            fh.write(" ".join(f"{v:.4f}" for v in row))
            fh.write("\n")
        fh.write("*\n")


def block_mean(S: np.ndarray, k: int) -> np.ndarray:
    ny, nx = (S.shape[0] // k) * k, (S.shape[1] // k) * k
    return S[:ny, :nx].reshape(ny // k, k, nx // k, k).mean(axis=(1, 3)).astype(np.float32)


def spc_quadratic(S: np.ndarray, dx: float, cfg: dict, half: int = 2) -> float:
    """Spc com a curvatura de um ajuste z = a + bx + cy + dx² + exy + fy² por mínimos quadrados numa janela
    (2·half+1)², centrada em cada pico significativo (poda de 5 % de Sz). −½(z_xx + z_yy) = −(d + f)."""
    sz = float(S.max() - S.min())
    idx, dyn = tb.significant_extrema(S, [cfg["F_wolf_pct"] / 100.0 * sz])
    r, c = np.divmod(idx, S.shape[1])
    ok = (r >= half) & (r < S.shape[0] - half) & (c >= half) & (c < S.shape[1] - half)
    r, c = r[ok], c[ok]
    oy, ox = np.mgrid[-half:half + 1, -half:half + 1]
    X, Y = ox.ravel() * dx, oy.ravel() * dx
    A = np.c_[np.ones_like(X), X, Y, X ** 2, X * Y, Y ** 2]
    pinv = np.linalg.pinv(A)                                         # (6, n)
    patches = np.stack([S[r + dy, c + dx_].astype(np.float64) for dy, dx_ in zip(oy.ravel(), ox.ravel())], axis=1)
    coef = patches @ pinv.T
    return float(np.mean(-(coef[:, 3] + coef[:, 5]))) if len(coef) else float("nan")


def main():
    ap = argparse.ArgumentParser(description="Recortes SL5 em SDF e Spd/Spc em variantes (validação).")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pattern", action="append", required=True, help="filtro de nome; repetir para vários scans")
    ap.add_argument("--lado-mm", type=float, default=25.0, help="lado do recorte quadrado central (mm)")
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = tb.load_config(None)
    rows = []
    for pat in a.pattern:
        files = sorted(Path(a.input).rglob(pat if pat.endswith(".laz") else pat + ".laz"))
        if not files:
            print(f"nenhum arquivo para {pat}")
            continue
        f = files[0]
        t0 = time.time()
        SL, dx, meta = sl5_surface(str(f), cfg)
        n = int(round(a.lado_mm / dx))
        cy, cx = SL.shape[0] // 2, SL.shape[1] // 2
        C = np.ascontiguousarray(SL[cy - n // 2: cy - n // 2 + n, cx - n // 2: cx - n // 2 + n])
        full = tb.feature_params(SL, dx, cfg)                        # superfície inteira (= resumo da v3.6)
        del SL
        sdf = out / f"{f.stem}_SL5_{a.lado_mm:g}mm.sdf"
        write_sdf(sdf, C, dx)
        base = {"arquivo": f.stem, "recorte_mm": a.lado_mm, "sdf": sdf.name}

        def add(variant, step, S, extra=None):
            o = tb.feature_params(S, step, cfg)
            rows.append({**base, "variante": variant, "passo_mm": step, "Sz_mm": float(S.max() - S.min()),
                         "Spd": o["Spd"], "Spc": o["Spc"], "S5p": o.get("S5p"), "S10z": o.get("S10z"),
                         "n_picos": o["feat_n_picos"], **(extra or {})})

        rows.append({**base, "variante": "superficie inteira (v3.6)", "passo_mm": dx, "Spd": full["Spd"],
                     "Spc": full["Spc"], "S5p": full["S5p"], "S10z": full["S10z"], "n_picos": full["feat_n_picos"]})
        add("recorte, nativo (comparar com MountainsMap)", dx, C,
            {"Spc_quadratico_5x5": spc_quadratic(C, dx, cfg)})
        for s_mm in (0.1, 0.25):
            add(f"recorte, S-filter {s_mm:g} mm", dx, tb.gauss(C, s_mm, dx).astype(np.float32))
        for k in (2, 4):
            add(f"recorte, média {k}x{k}", k * dx, block_mean(C, k))
        print(f"{f.stem}: {time.time() - t0:.0f} s, SDF {sdf.stat().st_size / 1e6:.0f} MB", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "validacao_features.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["sdf"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
