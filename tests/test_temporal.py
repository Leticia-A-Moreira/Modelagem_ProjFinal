"""Testes da análise temporal (Task 7).

Cobre as Design Properties 12, 13, 14, 15 e o example test 7.6.
"""

import numpy as np
import pandas as pd
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from p2.temporal import (
    associar,
    deslocamento,
    exportar_serie,
    serie_temporal,
)
from p2.tipos import COLUNAS_SERIE_TEMPORAL


# --- Property 12: associação recupera trilha verdadeira (Req 6.1) ---
@settings(max_examples=100, deadline=None)
@given(
    n=st.integers(1, 6),
    seed=st.integers(0, 10_000),
)
def test_prop12_associacao_recupera_trilha(n, seed):
    rng = np.random.default_rng(seed)
    # Objetos bem separados (grade de 100 px) e movimento pequeno (< 10 px).
    base = [(100.0 * i + 50.0, 100.0 * i + 50.0) for i in range(n)]
    movimento = rng.uniform(-5, 5, size=(n, 2))
    destino = [(base[i][0] + movimento[i, 0], base[i][1] + movimento[i, 1]) for i in range(n)]
    # Embaralha a ordem do quadro t+1 para forçar a associação a reordenar.
    perm = rng.permutation(n)
    destino_embaralhado = [destino[p] for p in perm]
    pares = associar(base, destino_embaralhado)
    # Reconstrói o mapeamento i (origem) -> índice verdadeiro.
    recuperado = {i: perm[j] for i, j in pares}
    assert len(pares) == n
    for i in range(n):
        assert recuperado[i] == i


# --- Property 13: deslocamento telescópico (Req 6.2) ---
@settings(max_examples=100, deadline=None)
@given(
    pts=st.lists(
        st.tuples(
            st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),
            st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=30,
    )
)
def test_prop13_telescopico(pts):
    soma_u = 0.0
    soma_v = 0.0
    for t in range(len(pts) - 1):
        du, dv = deslocamento(pts[t], pts[t + 1])
        soma_u += du
        soma_v += dv
    assert abs(soma_u - (pts[-1][0] - pts[0][0])) < 1e-6
    assert abs(soma_v - (pts[-1][1] - pts[0][1])) < 1e-6


# --- Property 14: sem interpolação através de lacunas (Req 6.3, 7.3) ---
@settings(max_examples=100, deadline=None)
@given(
    n=st.integers(3, 20),
    seed=st.integers(0, 10_000),
)
def test_prop14_sem_interpolacao_em_lacunas(n, seed):
    rng = np.random.default_rng(seed)
    det = {}
    for f in range(n):
        if rng.random() < 0.3:
            det[f] = None  # sem detecção
        else:
            det[f] = (float(rng.uniform(0, 100)), float(rng.uniform(0, 100)))
    df = serie_temporal("seq", det)

    frames_ord = sorted(det)
    pos = {f: i for i, f in enumerate(frames_ord)}
    for _, row in df.iterrows():
        f = int(row["frame"])
        tem_delta = not (pd.isna(row["delta_u"]) and pd.isna(row["delta_v"]))
        # Δc so pode existir se esta entrada tem deteccao e a PROXIMA entrada da
        # serie (posicao seguinte na ordem) tambem tem deteccao.
        i = pos[f]
        prox_existe = i + 1 < len(frames_ord)
        prox_ok = prox_existe and det[frames_ord[i + 1]] is not None and det[f] is not None
        if tem_delta:
            assert prox_ok
        # Quadro sem detecção nunca tem Δc nem centroide.
        if det[f] is None:
            assert not row["tem_deteccao"]
            assert pd.isna(row["centroide_u"]) and pd.isna(row["centroide_v"])
            assert pd.isna(row["delta_u"]) and pd.isna(row["delta_v"])
        # Se a proxima entrada NAO tem deteccao (lacuna), Δc nao atravessa a lacuna.
        if prox_existe and det[frames_ord[i + 1]] is None:
            assert pd.isna(row["delta_u"]) and pd.isna(row["delta_v"])


# --- Property 15: round-trip da série temporal (Req 7.2) ---
@settings(max_examples=50, deadline=None)
@given(
    n=st.integers(1, 15),
    seed=st.integers(0, 10_000),
)
def test_prop15_round_trip(tmp_path_factory, n, seed):
    rng = np.random.default_rng(seed)
    det = {}
    tempos = {}
    for f in range(n):
        tempos[f] = f / 30.0
        det[f] = None if rng.random() < 0.2 else (float(rng.uniform(0, 50)), float(rng.uniform(0, 50)))
    df = serie_temporal("seq", det, tempos)
    # Uma linha por quadro.
    assert len(df) == n
    # Quadros detectados == linhas com tem_deteccao True.
    n_det = sum(1 for v in det.values() if v is not None)
    assert int(df["tem_deteccao"].sum()) == n_det

    caminho = tmp_path_factory.mktemp("serie") / "serie.csv"
    exportar_serie(df, caminho)
    reread = pd.read_csv(caminho)
    assert list(reread.columns) == COLUNAS_SERIE_TEMPORAL
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), reread.reset_index(drop=True), check_dtype=False
    )


# --- Example test 7.6: rótulo/unidade do deslocamento (Req 6.4) ---
def test_76_colunas_deslocamento_em_pixels():
    det = {0: (1.0, 2.0), 1: (4.0, 6.0)}
    df = serie_temporal("seq", det)
    # Colunas de deslocamento nomeadas delta_u/delta_v (pixels na imagem).
    assert "delta_u" in df.columns and "delta_v" in df.columns
    row0 = df[df["frame"] == 0].iloc[0]
    assert row0["delta_u"] == 3.0  # 4 - 1
    assert row0["delta_v"] == 4.0  # 6 - 2


# --- Regressão: quadros amostrados com passo fixo devem ter Δc (gráfico vazio) ---
def test_regressao_quadros_amostrados_com_passo():
    # Amostragem com passo 15 (como no inventario), todos com deteccao.
    det = {
        0: (85.0, 125.0),
        15: (76.0, 118.0),
        30: (102.0, 139.0),
        45: (73.0, 129.0),
    }
    df = serie_temporal("seq", det)
    com_delta = df.dropna(subset=["delta_u", "delta_v"])
    # As 3 primeiras observacoes tem Δc para a seguinte; a ultima nao.
    assert len(com_delta) == 3
    row0 = df[df["frame"] == 0].iloc[0]
    assert row0["delta_u"] == 76.0 - 85.0
    assert row0["delta_v"] == 118.0 - 125.0
    # A ultima observacao nao tem proxima, entao Δc indefinido.
    assert pd.isna(df[df["frame"] == 45].iloc[0]["delta_u"])
