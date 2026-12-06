"""Testes da caracterização visual (Task 6).

Cobre as Design Properties 8, 9, 10 e 11.
"""

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.characterize import caracterizar_sequencia, exportar_atributos, medir_mascara
from p2.tipos import COLUNAS_ATRIBUTOS


def _retangulo(h_img, w_img, x1, y1, largura, altura):
    m = np.zeros((h_img, w_img), dtype=bool)
    m[y1 : y1 + altura, x1 : x1 + largura] = True
    return m


# --- Property 8: atributos de máscara conhecida (Req 5.1) ---
@settings(max_examples=100, deadline=None)
@given(
    largura=st.integers(2, 40),
    altura=st.integers(2, 40),
    x1=st.integers(0, 20),
    y1=st.integers(0, 20),
)
def test_prop8_retangulo_conhecido(largura, altura, x1, y1):
    h_img, w_img = 80, 80
    m = _retangulo(h_img, w_img, x1, y1, largura, altura)
    a = medir_mascara(m)
    assert a is not None
    assert a.area_px == largura * altura
    assert a.largura_px == largura
    assert a.altura_px == altura
    assert abs(a.razao_wh - largura / altura) < 1e-9
    # Centroide analítico do retângulo.
    assert abs(a.centroide_u - (x1 + (largura - 1) / 2)) < 1e-9
    assert abs(a.centroide_v - (y1 + (altura - 1) / 2)) < 1e-9


# --- Property 9: faixas de atributos aparentes (Req 5.2) ---
@settings(max_examples=100, deadline=None)
@given(
    largura=st.integers(1, 60),
    altura=st.integers(1, 60),
    x1=st.integers(0, 15),
    y1=st.integers(0, 15),
)
def test_prop9_faixas(largura, altura, x1, y1):
    h_img, w_img = 80, 80
    largura = min(largura, w_img - x1)
    altura = min(altura, h_img - y1)
    m = _retangulo(h_img, w_img, x1, y1, largura, altura)
    a = medir_mascara(m)
    assert a is not None
    assert 0 < a.area_px <= h_img * w_img
    assert 0 < a.largura_px <= w_img
    assert 0 < a.altura_px <= h_img
    assert 0 < a.proporcao_imagem <= 1.0


# --- Property 10: round-trip de atributos no CSV (Req 5.3) ---
@settings(max_examples=50, deadline=None)
@given(
    n=st.integers(1, 6),
    seed=st.integers(0, 10_000),
)
def test_prop10_round_trip(tmp_path_factory, n, seed):
    rng = np.random.default_rng(seed)
    mascaras = {}
    for i in range(n):
        largura = int(rng.integers(2, 30))
        altura = int(rng.integers(2, 30))
        mascaras[i] = _retangulo(60, 60, int(rng.integers(0, 20)), int(rng.integers(0, 20)), largura, altura)
    df = caracterizar_sequencia(mascaras)
    assert len(df) == n  # uma linha por quadro com máscara não vazia
    caminho = tmp_path_factory.mktemp("attr") / "atributos.csv"
    exportar_atributos(df, caminho)
    reread = pd.read_csv(caminho)
    assert list(reread.columns) == ["frame", *COLUNAS_ATRIBUTOS]
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True),
        reread.reset_index(drop=True),
        check_dtype=False,
    )


# --- Property 11: máscara vazia sem atributos (Req 5.4) ---
@settings(max_examples=100, deadline=None)
@given(
    h=st.integers(1, 50),
    w=st.integers(1, 50),
)
def test_prop11_mascara_vazia(h, w):
    m = np.zeros((h, w), dtype=bool)
    assert medir_mascara(m) is None


def test_prop11_vazia_omitida_da_sequencia():
    mascaras = {
        0: np.zeros((20, 20), dtype=bool),
        1: _retangulo(20, 20, 2, 2, 5, 5),
        2: np.zeros((20, 20), dtype=bool),
    }
    df = caracterizar_sequencia(mascaras)
    assert list(df["frame"]) == [1]
