"""
test_pipeline.py – Pipeline em lote, receita e leitura do projeto pelo app.

Usa um LAZ sintético pequeno (220 × 20 mm, dx = 0,05 mm). Um teste opcional confere um arquivo real
contra resultados já calculados: defina TEXTURELAB_REF_LAZ (arquivo .laz) e TEXTURELAB_REF_DIR
(pasta com o resumo.json desse arquivo, ex.: Resultados_v2/A1/<arquivo>).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "TextureLab"))

import texturelab_batch as tb  # noqa: E402
from components.project_reader import Project  # noqa: E402

laspy = pytest.importorskip("laspy")


def _write_laz(path: Path, seed: int = 0, nx: int = 4400, ny: int = 400, dx: float = 0.05):
    """Superfície auto-afim sintética gravada como grade completa (Y mais rápido), em mm."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(ny, dx)[:, None]
    fx = np.fft.rfftfreq(nx, dx)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spec = (rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)) * f ** -1.6
    spec[0, 0] = 0
    z = np.fft.irfft2(spec, s=(ny, nx))
    z = z / z.std() * 0.4                                    # ~0,4 mm rms
    xi, yi = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")    # [x, y], Y mais rápido
    hdr = laspy.LasHeader(point_format=0, version="1.2")
    hdr.scales = np.array([1e-3, 1e-3, 1e-6])
    hdr.offsets = np.array([0.0, 0.0, 0.0])
    las = laspy.LasData(hdr)
    las.X = (xi.ravel() * 50).astype(np.int32)              # 50 × 1e-3 = 0,05 mm
    las.Y = (yi.ravel() * 50).astype(np.int32)
    las.Z = np.round(z.T.ravel() / 1e-6).astype(np.int32)
    las.write(str(path))


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    d = tmp_path_factory.mktemp("proj")
    laz = d / "laz"
    laz.mkdir()
    for i, name in enumerate(["T1xx_AC_MP1_3DT_NR01_20240101", "T1xx_AC_MP2_3DT_NR01_20240101"]):
        _write_laz(laz / f"{name}.laz", seed=i)
    out = d / "out"
    cfg = tb.load_config(None)
    for f in sorted(laz.glob("*.laz")):
        r = tb.process_file(str(f), str(out), cfg)
        assert r["status"] == "ok", r.get("erro")
    tb.write_project_index(out)
    return {"laz": laz, "out": out, "cfg": cfg}


def test_results_and_viewer_data(project):
    od = project["out"] / "T1" / "T1xx_AC_MP1_3DT_NR01_20240101"
    r = json.loads((od / "resumo.json").read_text(encoding="utf-8"))
    assert r["versao_script"] == tb.VERSION
    assert r["receita"]["hash"] == r["receita_hash"]
    assert 0 < r["MPD"] < 5 and "ETD" not in r
    assert 0 < r["g_factor_media"] < 100 and r["g_factor_n_segmentos"] == r["A_n_segmentos_validos"]
    assert r["A_n_segmentos_validos"] > 0
    assert "H_macro" in r and "SL5_Sq" in r and "MICRO_Sq" in r
    assert 0 <= r["W_fracao_micro"] <= 1 and -1 <= r["W2_anisotropia_macro"] <= 1
    for name in ("cadeiaA_segmentos.csv", "espectro_terco_oitava.csv", "psd_media.csv", "previa.npz",
                 "visualizacao.npz", "ondaletas_perfil.csv", "ondaletas_2d.csv", "TOP_psd_radial.csv",
                 "TOP20_psd_radial.csv"):
        assert (od / name).exists(), name
    for k in ("SL5_Spd", "SL5_Spc", "SL5_S5p", "SL5_S10z", "SL5_Spd_w01", "SL5_Spd_w10", "SL5_Spc_w01",
              "SL5_Spc_w10", "MICRO_Spd", "MICRO_Spc", "TOP_corte_mm", "TOP_frac_area", "TOP_rms_micro",
              "TOP_rms_macro", "TOP20_corte_mm", "TOP20_frac_area", "TOP20_rms_micro", "TOP20_rms_macro"):
        assert r.get(k) is not None and np.isfinite(r[k]), k
    assert r["SL5_Spd_w01"] >= r["SL5_Spd"] >= r["SL5_Spd_w10"] > 0
    keys = list(r)
    assert keys.index("MICRO_status") < keys.index("SL5_Spd")              # colunas novas depois das antigas
    assert keys.index("TOP20_rms_macro") < keys.index("MICRO_Spd_sb") < keys.index("SL5_Spd_sb")   # _sb no fim
    for k in ("SL5_Spd_sb", "SL5_Spc_sb", "SL5_S5p_sb", "SL5_S10z_sb", "MICRO_Spd_sb"):
        assert r.get(k) is not None and np.isfinite(r[k]), k
    assert r["SL5_feat_n_picos_sb"] <= r["SL5_feat_n_picos"]
    for k in ("MPD_MICRO_b1", "MPD_MICRO_b2"):                            # 3.7.1: MPD micro, no fim
        assert r.get(k) is not None and 0 < r[k] < r["MPD"], k
    assert r["n_baselines_MICRO"] > 0 and 0 <= r["dropout_MICRO"] <= 1
    assert keys.index("SL5_Spd_sb") < keys.index("MPD_MICRO_b1") < keys.index("dropout_MICRO")
    with np.load(od / "visualizacao.npz", allow_pickle=False) as v:
        assert int(v["versao_formato"]) == tb.FORMAT_VERSION
        for ch in ("SF", "SL5", "MICRO"):
            mr, h = v[f"{ch}_abbott_mr_pct"], v[f"{ch}_abbott_altura_mm"]
            assert mr[0] == 0 and mr[-1] == 100 and np.all(np.diff(h) <= 1e-6)    # curva decrescente
            assert v[f"{ch}_hist_contagem"].sum() > 0
        assert v["A_perfil_limpo"].shape == v["A_perfil_passa_baixa"].shape
        assert v["SL5_previa"].ndim == 2
        assert np.all(np.diff(v["g_seg_z"]) <= 0) and 0 < float(v["g_seg_g"]) < 100
    seg = __import__("pandas").read_csv(od / "cadeiaA_segmentos.csv")
    assert seg.loc[seg["valido"], "g_pct"].mean() == pytest.approx(r["g_factor_media"])


def test_g_factor_annex_b():
    """DIN ISO 10844:2024-11 Anexo B: casos com resposta conhecida."""
    g, z, zmid = tb.g_factor(np.array([1.0, 0.0, -1.0]))             # D_cum = 0, 50, 100 %; z_mid = 0
    assert g == pytest.approx(50.0) and zmid == pytest.approx(0.0) and list(z) == [1.0, 0.0, -1.0]
    g, *_ = tb.g_factor(np.linspace(-1, 1, 201))                      # distribuição simétrica -> 50 %
    assert g == pytest.approx(50.0)
    plateau = np.zeros(200)
    plateau[::20] = -2.0                                               # textura negativa: vales estreitos
    g, _, zmid = tb.g_factor(plateau)
    assert g > 85 and zmid < 0
    g_pos, *_ = tb.g_factor(-plateau)                                  # textura positiva: picos estreitos
    assert g_pos < 15
    assert tb.g_factor(np.full(10, 3.0))[0] != tb.g_factor(np.full(10, 3.0))[0]   # perfil plano -> NaN
    g1, *_ = tb.g_factor(plateau + 5.0)                                # média zero: independe do nível
    assert g1 == pytest.approx(g)


def test_recipe_decides_recalculation(project, tmp_path):
    f = str(sorted(project["laz"].glob("*.laz"))[0])
    out = project["out"]
    assert tb.is_current(out, f, tb.recipe(f, project["cfg"]))
    cfg2 = dict(project["cfg"], A_spike_alpha=3.5)
    assert not tb.is_current(out, f, tb.recipe(f, cfg2))                # configuração mudou
    copy = tmp_path / Path(f).name
    copy.write_bytes(Path(f).read_bytes()[:-10] + b"0123456789")
    assert tb.recipe(str(copy), project["cfg"])["hash"] != tb.recipe(f, project["cfg"])["hash"]  # LAZ mudou


def test_load_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"A_spike_alfa": 3.5}', encoding="utf-8")
    with pytest.raises(SystemExit):
        tb.load_config(str(p))
    p.write_text('{"A_spike_alpha": 3.5}', encoding="utf-8")
    assert tb.load_config(str(p))["A_spike_alpha"] == 3.5
    assert tb.CFG["A_spike_alpha"] == 3.0                              # padrão intacto


def test_project_folder_and_zip_read_the_same(project):
    out = project["out"]
    meta = json.loads((out / "projeto.json").read_text(encoding="utf-8"))
    assert meta["n_arquivos"] == 2 and meta["n_ok"] == 2 and all(i["visualizacao"] for i in meta["arquivos"])
    pkg = tb.pack_project(out)
    a, b, c = Project(out), Project(pkg), Project(pkg.read_bytes(), name=pkg.name)
    for p in (a, b, c):
        assert p.warnings == []
        assert list(p.index["arquivo"]) == list(a.index["arquivo"])
    arq = a.index["arquivo"][0]
    assert a.summary().equals(b.summary()) and b.summary().equals(c.summary())
    va, vb = a.view(arq), b.view(arq)
    assert va.keys() == vb.keys() and all(np.array_equal(va[k], vb[k]) for k in va)
    assert a.table(arq, "espectro_terco_oitava.csv").equals(b.table(arq, "espectro_terco_oitava.csv"))
    z, step = b.preview(arq)
    assert z.ndim == 2 and step > 0


def test_old_results_without_index(project, tmp_path):
    """Pasta antiga (sem projeto.json nem visualizacao.npz) abre com aviso, só leitura."""
    src = project["out"] / "T1" / "T1xx_AC_MP1_3DT_NR01_20240101"
    dst = tmp_path / "old" / "T1" / src.name
    dst.mkdir(parents=True)
    r = json.loads((src / "resumo.json").read_text(encoding="utf-8"))
    r["versao_script"] = "2.0.0"
    (dst / "resumo.json").write_text(json.dumps(r), encoding="utf-8")
    p = Project(tmp_path / "old")
    assert len(p.index) == 1 and not p.index["visualizacao"][0]
    assert ("warn_old_core", {"vers": "2.0.0"}) in p.warnings and ("warn_no_index", {}) in p.warnings
    assert p.view(p.index["arquivo"][0]) == {}
    assert not (tmp_path / "old" / "projeto.json").exists()             # o app não grava nada


def test_reader_never_unpickles(project, tmp_path):
    out = project["out"]
    arq = Project(out).index["arquivo"][0]
    bad = tmp_path / "bad"
    import shutil
    shutil.copytree(out, bad)
    folder = bad / Project(bad).index["pasta"][0]
    np.savez(folder / "visualizacao.npz", x=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        Project(bad).view(arq)


@pytest.mark.skipif(not (os.environ.get("TEXTURELAB_REF_LAZ") and os.environ.get("TEXTURELAB_REF_DIR")),
                    reason="defina TEXTURELAB_REF_LAZ e TEXTURELAB_REF_DIR para o teste com arquivo real")
def test_real_file_matches_reference(tmp_path):
    laz, ref_dir = os.environ["TEXTURELAB_REF_LAZ"], Path(os.environ["TEXTURELAB_REF_DIR"])
    r = tb.process_file(laz, str(tmp_path), tb.load_config(None))
    ref = json.loads((ref_dir / "resumo.json").read_text(encoding="utf-8"))
    assert r["status"] == "ok"
    for k, v in ref.items():
        if isinstance(v, float) and not k.endswith("_s") and k != "pico_memoria_processo_gb":
            assert r[k] == pytest.approx(v, rel=1e-9, abs=1e-12), k


def test_wavelet_profile_band_and_energy():
    """Senoide de λ = 1 mm cai na oitava [0,704; 1,408] mm (dx = 0,011 mm); a energia somada nas
    oitavas recupera a variância do perfil."""
    pytest.importorskip("pywt")
    dx, n = 0.011, 23000
    x = np.arange(n) * dx
    Z = np.tile(0.2 * np.sin(2 * np.pi * x / 1.0), (60, 1)).astype(np.float32)
    out, b = tb.chain_wavelet_profile(Z, dx, tb.load_config(None))
    top = b.loc[b["fracao_energia"].idxmax()]
    assert top["lambda_min_mm"] <= 1.0 <= top["lambda_max_mm"] and top["fracao_energia"] > 0.8
    var = (b["rms_um"] ** 2).sum() * 1e-6
    assert var == pytest.approx(0.2 ** 2 / 2, rel=0.05)
    assert out["W_fracao_micro"] < 0.2                                   # 1 mm é macro


def test_wavelet_2d_anisotropy():
    """Listras que variam ao longo da via -> anisotropia ≈ +1; através da via -> ≈ −1."""
    pytest.importorskip("pywt")
    dx = 0.011
    cfg = tb.load_config(None)
    yy, xx = np.mgrid[0:512, 0:1024] * dx
    along = np.sin(2 * np.pi * xx / 1.0).astype(np.float32)             # varia com x (eixo 1 = via)
    across = np.sin(2 * np.pi * yy / 1.0).astype(np.float32)            # varia com y (eixo 0 = largura)
    a, _ = tb.wavelet_2d(along, dx, cfg)
    c, _ = tb.wavelet_2d(across, dx, cfg)
    assert a["W2_anisotropia_macro"] > 0.95 and c["W2_anisotropia_macro"] < -0.95


def test_pack_name_with_dot(tmp_path, project):
    """Pasta com ponto no nome (Resultados_v3.2) gera Resultados_v3.2.tlproj, sem sobrescrever outro pacote."""
    import shutil
    dotted = tmp_path / "Resultados_v3.2"
    shutil.copytree(project["out"], dotted)
    other = tmp_path / "Resultados_v3.tlproj"
    other.write_bytes(b"antigo")
    dest = tb.pack_project(dotted)
    assert dest.name == "Resultados_v3.2.tlproj" and other.read_bytes() == b"antigo"


def test_radial_psd_recovers_hurst():
    """Superfície auto-afim isotrópica com H = 0,6 (|F| ∝ q^-(1+H)) -> H2D_macro ≈ 0,6; variância ≈ soma(PSD)."""
    rng = np.random.default_rng(1)
    dx, ny, nx, H = 0.05, 1024, 4096, 0.6
    fy = np.fft.fftfreq(ny, dx)[:, None]
    fx = np.fft.rfftfreq(nx, dx)[None, :]
    q = np.hypot(fx, fy)
    q[0, 0] = 1.0
    F = (rng.normal(size=q.shape) + 1j * rng.normal(size=q.shape)) * q ** -(1 + H)
    F[0, 0] = 0
    z = np.fft.irfft2(F, s=(ny, nx))
    cfg = dict(tb.load_config(None), R_tile=1024)
    out, df = tb.radial_psd(z, dx, cfg)
    assert out["H2D_macro"] == pytest.approx(H, abs=0.08) and out["H2D_macro_R2"] > 0.95


def test_height_percentiles_and_g3d():
    h = np.r_[np.zeros(900), np.full(100, -10.0)]                      # plano com 10 % de vales fundos
    curve = tb.material_ratio_curve(h, 10001)
    o = tb.height_percentiles(h, curve)
    assert o["P50"] == pytest.approx(1.0) and o["P95"] == pytest.approx(1.0)   # média = −1 -> topo = +1
    assert o["P90_P70"] == pytest.approx(1.0)


def test_robust_skewness():
    """Bowley da exponencial = ln(4/3)/ln 3 ≈ 0,262; uma normal com 0,3 % de vales muito fundos tem Ssk
    fortemente negativo, mas o Ssk aparado (0,5 % e 2 % por cauda) volta para perto de zero."""
    rng = np.random.default_rng(0)
    e = rng.exponential(1.0, 400_000)
    o = tb.robust_skewness(e, tb.material_ratio_curve(e, 10001), (0.5, 2.0))
    assert o["Ssk_bowley"] == pytest.approx(np.log(4 / 3) / np.log(3), abs=0.01)
    n = rng.normal(0.0, 1.0, 400_000)
    n[:1200] = -15.0                                                   # 0,3 % de vales fundos
    raw = float(np.mean((n - n.mean()) ** 3) / np.std(n) ** 3)
    o = tb.robust_skewness(n, tb.material_ratio_curve(n, 10001), (0.5, 2.0))
    assert raw < -3
    assert abs(o["Ssk_trim05"]) < 0.08 and abs(o["Ssk_trim2"]) < 0.08 and abs(o["Ssk_bowley"]) < 0.02


def test_g_factor_3d_patches():
    """Plano com poços estreitos (10 % da área): cada trecho de 100 mm tem z_mid no meio da profundidade
    e g ≈ 90 %; dois trechos de 100 mm numa faixa de 200 × 20 mm em células de 0,5 mm."""
    dx = 0.5
    S = np.zeros((40, 400))
    S[::10, :] = -2.0                                                  # 4 de 40 linhas = 10 % fundos
    o = tb.g_factor_3d(S, dx, tb.load_config(None))
    assert o["g3D_n_trechos"] == 2 and o["g3D_pct"] == pytest.approx(90.0, abs=0.5)


def test_filters_match_standards():
    """ISO 16610-61: gaussiano transmite 50 % em λc (S 0,05; L 0,5; L 5 mm). ISO 13473-1 Anexo D: passa-baixa
    2,40 mm ida e volta transmite 50 % em 2,40 mm. ISO 13473-4: terço de oitava −3 dB nas bordas."""
    sys.path.insert(0, str(HERE.parent.parent / "tools"))
    import verificar_filtros as vf
    for lc in (0.05, 0.5, 5.0):
        assert vf.measure_gauss(lc, np.array([lc]))[0] == pytest.approx(0.5, abs=0.005)
    assert vf.measure_chain_a_lp(np.array([2.4]))[0] == pytest.approx(0.5, abs=0.005)
    g = vf.third_octave_response(5.0, 0.1, [5.0, 5.0 * 10 ** 0.05])
    assert g[0] == pytest.approx(0.0, abs=0.05) and g[1] == pytest.approx(-3.01, abs=0.1)


# ------------------------------------------------------------------------------------------
# 3.6.0: parâmetros de feature (poda de Wolf) e PSD do topo
# ------------------------------------------------------------------------------------------
def _brute_dynamics(z):
    """Dinâmica por definição: para cada máximo regional p, o maior nível l em que a componente de
    {z >= l} (vizinhança de 8) que contém p também contém um ponto mais alto que p; dyn = z_p − l."""
    from scipy import ndimage
    st = np.ones((3, 3))
    levels = np.unique(z)[::-1]
    lab_cache = {}
    out = {}
    mx = ndimage.maximum_filter(z, footprint=st, mode="constant", cval=-np.inf) == z
    for p in zip(*np.nonzero(mx)):
        zp = z[p]
        if zp == z.max():
            continue
        for lv in levels[levels < zp]:
            if lv not in lab_cache:
                lab_cache[lv] = ndimage.label(z >= lv, structure=st)[0]
            lab = lab_cache[lv]
            if (z[lab == lab[p]] > zp).any():
                out[p[0] * z.shape[1] + p[1]] = zp - lv
                break
    return out


def test_peak_dynamics_match_definition():
    from scipy import ndimage
    rng = np.random.default_rng(3)
    z = ndimage.gaussian_filter(rng.normal(size=(40, 50)), 1.5).astype(np.float32)
    ref = _brute_dynamics(z)
    idx, dyn = tb.significant_extrema(z, [1e-9])
    got = {int(i): float(d) for i, d in zip(idx, dyn) if np.isfinite(d)}
    assert set(got) == set(ref)
    for k in ref:
        assert got[k] == pytest.approx(ref[k], abs=1e-6)


def _bumps(heights, sigma=0.3, dx=0.02, pitch=3.0, n_side=None):
    """Montes gaussianos A·exp(−r²/2σ²) numa grade regular (pitch mm): curvatura no pico
    −½(z_xx + z_yy) = A/σ² e dinâmica ≈ A (selas ≈ 0)."""
    n_side = n_side or int(np.ceil(np.sqrt(len(heights))))
    n = int(round(n_side * pitch / dx))
    y, x = (np.mgrid[0:n, 0:n] + 0.5) * dx
    z = np.zeros((n, n))
    for k, a in enumerate(heights):
        cy, cx = (k // n_side + 0.5) * pitch, (k % n_side + 0.5) * pitch
        z += a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    return z.astype(np.float32), dx, n * dx


def test_feature_params_wolf_pruning_on_bumps():
    # 6 montes grandes, 4 entre 1 % e 5 % de Sz (só contam na poda de 1 %), 2 abaixo de 1 % (nunca)
    big = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    mid = [0.03, 0.03, 0.025, 0.02]
    tiny = [0.005, 0.004]
    hs = big + mid + tiny
    z, dx, side = _bumps(hs, n_side=4)
    z = np.concatenate([z, -_bumps([0.4, 0.35, 0.3, 0.25, 0.2, 0.15], n_side=4)[0]], axis=0)   # vales embaixo
    area = z.shape[0] * z.shape[1] * dx * dx
    cfg = tb.load_config(None)
    o = tb.feature_params(z, dx, cfg)
    mean = float(z.astype(np.float64).mean())
    assert o["feat_n_picos"] == 6 and o["Spd"] == pytest.approx(6 / area)
    assert o["Spd_w01"] == pytest.approx(10 / area) and o["Spd_w10"] == pytest.approx(6 / area)
    assert o["Spc"] == pytest.approx(np.mean(big) / 0.3 ** 2, rel=0.01)
    assert o["Spc_w01"] == pytest.approx(np.mean(big + mid) / 0.3 ** 2, rel=0.01)
    assert o["S5p"] == pytest.approx(np.mean(big[:5]) - mean, abs=1e-3)
    assert o["feat_n_vales"] == 6
    assert o["S5v"] == pytest.approx(np.mean([0.4, 0.35, 0.3, 0.25, 0.2]) + mean, abs=1e-3)
    assert o["S10z"] == pytest.approx(o["S5p"] + o["S5v"])
    assert o["feat_poda_mm"] == pytest.approx(0.05 * (z.max() - z.min()))
    m = tb.feature_params(z, dx, cfg, pits=False, variants=False)
    assert set(m) == {"feat_poda_mm", "Spd", "Spc", "feat_n_picos", "Spd_sb", "Spc_sb", "feat_n_picos_sb"}
    assert o["feat_n_picos_sb"] <= o["feat_n_picos"] and o["feat_n_vales_sb"] <= o["feat_n_vales"]
    assert list(o).index("S10z") < list(o).index("Spd_sb")                 # colunas _sb depois das da 3.6


def _ref_edge_hills(z, h):
    """Referência independente (lenta) da exclusão de borda: bacias por subida mais íngreme, grafo de
    regiões com sela = maior mínimo do par na fronteira, poda de Wolf fundindo o motivo de menor altura
    local no vizinho da sela mais alta, até todos terem altura >= h. Devolve {pico: toca a borda}."""
    ny, nx = z.shape
    nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    up = {}
    for y in range(ny):
        for x in range(nx):
            best = (y, x)
            for a, b in nb:
                if 0 <= y + a < ny and 0 <= x + b < nx and z[y + a, x + b] > z[best]:
                    best = (y + a, x + b)
            up[(y, x)] = best
    lab = {}
    for p in up:
        q = p
        while up[q] != q:
            q = up[q]
        lab[p] = q
    adj = {r: {} for r in set(lab.values())}
    for (y, x), r in lab.items():
        for a, b in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if 0 <= y + a < ny and 0 <= x + b < nx:
                o = lab[(y + a, x + b)]
                if o != r:
                    s_ = min(z[y, x], z[y + a, x + b])
                    if s_ > adj[r].get(o, -np.inf):
                        adj[r][o] = adj[o][r] = s_
    peak = {r: r for r in adj}
    owner = {r: r for r in adj}
    while True:
        cand = [(z[peak[r]] - max(adj[r].values()), r) for r in adj if adj[r]]
        if not cand:
            break
        hgt, r = min(cand)
        if hgt >= h:
            break
        n_ = max(adj[r], key=adj[r].get)
        for o, s_ in adj.pop(r).items():
            del adj[o][r]
            if o != n_ and s_ > adj[n_].get(o, -np.inf):
                adj[n_][o] = adj[o][n_] = s_
        if z[peak[r]] > z[peak[n_]]:
            peak[n_] = peak[r]
        for k in owner:
            if owner[k] == r:
                owner[k] = n_
    border = {owner[lab[(y, x)]] for y in range(ny) for x in range(nx) if y in (0, ny - 1) or x in (0, nx - 1)}
    return {peak[r]: (r in border) for r in adj}


def test_edge_exclusion_matches_watershed_reference():
    from scipy import ndimage
    rng = np.random.default_rng(5)
    z = ndimage.gaussian_filter(rng.normal(size=(45, 60)), 1.2).astype(np.float32)
    for frac in (0.02, 0.05, 0.1):
        h = frac * float(z.max() - z.min())
        idx, dyn, masks = tb.significant_extrema(z, [h], edge=True)
        sig = dyn >= h
        got = {divmod(int(i), z.shape[1]): bool(e) for i, e, s_ in zip(idx, masks[h], sig) if s_}
        assert got == _ref_edge_hills(z, h)


def test_top_psd_band_rms_and_cut():
    dx, n = 0.02, 1024
    x = np.arange(n) * dx
    z = np.broadcast_to(0.1 * np.sin(2 * np.pi * x / 1.28), (n, n)).astype(np.float32)   # λ = 1,28 mm
    cfg = tb.load_config(None)
    cfg["R_tile"] = 512
    # corte bem abaixo do vale: z_topo = z + const -> RMS da senoide inteira (0,1/√2) na faixa macro
    cfg["T_cut_sq"] = -100.0
    o, df = tb.top_psd(z, dx, cfg, "TOP", "sq")
    assert o["TOP_frac_area"] == 1.0
    assert o["TOP_rms_macro"] == pytest.approx(0.1 / np.sqrt(2), rel=0.03)
    assert o["TOP_rms_micro"] < 0.01 * o["TOP_rms_macro"]
    assert {"q_por_mm", "lambda_mm", "PSD2D_mm4", "n_modos"} <= set(df)
    cfg = tb.load_config(None)
    cfg["R_tile"] = 512
    o, _ = tb.top_psd(z, dx, cfg, "TOP", "sq")                    # c = 0,5·Sq = 0,5·0,1/√2
    assert o["TOP_corte_mm"] == pytest.approx(0.5 * 0.1 / np.sqrt(2), rel=1e-3)
    assert o["TOP_frac_area"] == pytest.approx(0.5 - np.arcsin(0.5 / np.sqrt(2)) / np.pi, abs=0.01)
    rng = np.random.default_rng(0)
    o, _ = tb.top_psd(rng.normal(size=(600, 600)).astype(np.float32), dx, cfg, "TOP20", "smr")
    assert o["TOP20_frac_area"] == pytest.approx(0.20, abs=0.002)


def test_micro_mpd_sinusoid_ramp_and_dropout():
    """MPD micro (3.7.1): senoide de amplitude A com período inteiro em cada meia base -> MSD = A,
    independente de rampa; bases com > 10 % de dropout ficam de fora; S-filter opcional atenua."""
    dx, nx, ny = 0.01, 1000, 9
    x = np.arange(nx) * dx
    A = 0.02
    z = A * np.sin(2 * np.pi * x / 0.25) + 0.3 * x              # λ = 0,25 mm + rampa forte
    S = np.broadcast_to(z, (ny, nx)).astype(np.float32)
    rows = np.arange(ny)
    drop = np.zeros((ny, nx), bool)
    cfg = tb.load_config(None)
    o = tb.micro_mpd(S, drop, rows, dx, cfg)
    for k, npts in (("MPD_MICRO_b1", 100), ("MPD_MICRO_b2", 200)):  # referência: ISO 13473-1 com polyfit
        t = np.arange(npts)
        ref = []
        for b in range(nx // npts):
            seg = z[b * npts:(b + 1) * npts]
            seg = seg - np.polyval(np.polyfit(t, seg, 1), t)
            ref.append((seg[:npts // 2].max() + seg[npts // 2:].max()) / 2 - seg.mean())
        assert o[k] == pytest.approx(np.mean(ref), rel=1e-6)
        assert o[k] == pytest.approx(A, rel=0.05)                # a rampa sai; sobra ~A
    o0 = tb.micro_mpd((S - 0.3 * x).astype(np.float32), drop, rows, dx, cfg)
    assert o0["MPD_MICRO_b1"] == pytest.approx(o["MPD_MICRO_b1"], rel=1e-4)   # independe da rampa
    assert o["n_baselines_MICRO"] == ny * 10 and o["dropout_MICRO"] == 0.0
    drop[0, :50] = True                                          # 1ª base da linha 0: 50 % dropout
    drop[1, 100:105] = True                                      # 2ª base da linha 1: 5 % (fica)
    o2 = tb.micro_mpd(S, drop, rows, dx, cfg)
    assert o2["n_baselines_MICRO"] == ny * 10 - 1
    assert o2["dropout_MICRO"] == pytest.approx(55 / (ny * nx))
    cfg["M_S_mm"] = 0.3                                          # S = 1,2·λ: transmissão ~37 %
    o3 = tb.micro_mpd(S, np.zeros_like(drop), rows, dx, cfg)
    assert 0.3 * A < o3["MPD_MICRO_b1"] < 0.45 * A
