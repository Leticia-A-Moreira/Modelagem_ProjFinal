"""Testes do pré-processamento e logging (Task 2).

Cobre as Design Properties 1, 2 e 3.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.preprocess import preparar_quadro, registrar_transformacao
from p2.tipos import COLUNAS_TRANSFORMACOES


def _hash(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


# --- Property 1: log completo de transformações (Req 1.1) ---
@settings(max_examples=100, deadline=None)
@given(n=st.integers(min_value=1, max_value=20))
def test_prop1_log_completo(tmp_path_factory, n):
    log = tmp_path_factory.mktemp("log") / "transformacoes.csv"
    for i in range(n):
        registrar_transformacao(
            log_path=log,
            id_quadro=f"q{i}",
            tipo="bicubico",
            parametros={"fator": 2},
            arquivo_origem=f"orig_{i}.png",
            arquivo_saida=f"out_{i}.png",
        )
    df = pd.read_csv(log)
    assert len(df) == n
    assert list(df.columns) == COLUNAS_TRANSFORMACOES
    # Nenhum campo vazio.
    assert not df.isnull().any().any()
    assert (df.astype(str).apply(lambda c: c.str.len() > 0)).all().all()


# --- Property 2: original preservado (Req 1.2) ---
@settings(max_examples=100, deadline=None)
@given(
    h=st.integers(min_value=2, max_value=32),
    w=st.integers(min_value=2, max_value=32),
    metodo=st.sampled_from(["original", "bicubico"]),
)
def test_prop2_original_preservado(tmp_path_factory, h, w, metodo):
    base = tmp_path_factory.mktemp("prep")
    log = base / "transformacoes.csv"
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    # Primeira passada cria o _original.png.
    preparar_quadro(img, "q0", log, "original", base)
    orig = base / "q0_original.png"
    h_antes = _hash(orig)

    # Nova transformação não deve alterar o original.
    preparar_quadro(img, "q0", log, metodo, base)
    assert orig.exists()
    assert _hash(orig) == h_antes


# --- Property 3: vínculo original<->saída (Req 1.3, 8.2) ---
@settings(max_examples=100, deadline=None)
@given(
    h=st.integers(min_value=2, max_value=32),
    w=st.integers(min_value=2, max_value=32),
)
def test_prop3_vinculo_origem_saida(tmp_path_factory, h, w):
    base = tmp_path_factory.mktemp("prep")
    log = base / "transformacoes.csv"
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    preparar_quadro(img, "q0", log, "bicubico", base)
    df = pd.read_csv(log)
    linha = df.iloc[-1]
    origem = Path(linha["arquivo_origem"])
    saida = Path(linha["arquivo_saida"])
    assert origem.exists() and saida.exists()
    assert origem != saida


def test_preserva_original_em_caminho_com_acento(tmp_path):
    """Regressão: caminho não-ASCII (como 'Matérias') deve gravar os arquivos.

    cv2.imwrite falha silenciosamente em caminhos com acento no Windows; o original
    precisa existir de fato em disco após a transformação.
    """
    base = tmp_path / "Matérias_acentuação"
    log = base / "transformacoes.csv"
    img = np.full((8, 10, 3), 127, dtype=np.uint8)

    saida, caminho = preparar_quadro(img, "q0", log, "bicubico", base)
    original = base / "q0_original.png"
    assert original.exists(), "o quadro original deveria existir em disco"
    assert caminho.exists(), "a saida transformada deveria existir em disco"
    assert original.stat().st_size > 0 and caminho.stat().st_size > 0
    # Confere o que foi gravado no CSV aponta para arquivos reais.
    df = pd.read_csv(log)
    assert Path(df.iloc[-1]["arquivo_origem"]).exists()
    assert Path(df.iloc[-1]["arquivo_saida"]).exists()


def test_exemplo_bicubico_dobra(tmp_path):
    img = np.zeros((8, 10, 3), dtype=np.uint8)
    saida, caminho = preparar_quadro(
        img, "q0", tmp_path / "t.csv", "bicubico", tmp_path
    )
    assert saida.shape[:2] == (16, 20)
    assert caminho.exists()
    reread = cv2.imread(str(caminho))
    assert reread.shape[:2] == (16, 20)
