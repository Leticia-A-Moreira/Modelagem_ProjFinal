"""Testes de reprodutibilidade (Task 10).

Cobre as Design Properties 16 (nomeação distinta) e 17 (idempotência do núcleo
determinístico).
"""

import json

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.characterize import caracterizar_sequencia
from p2.compare import CONDICOES
from p2.repro import nome_artefato, registrar_execucao
from p2.temporal import serie_temporal

_LABEL = st.text(
    alphabet=st.characters(min_codepoint=48, max_codepoint=122),
    min_size=1,
    max_size=12,
)


# --- Property 16: nomeação distinta por sequência/condição (Req 8.2) ---
@settings(max_examples=100, deadline=None)
@given(
    seq_a=_LABEL,
    seq_b=_LABEL,
    cond_a=st.sampled_from(CONDICOES),
    cond_b=st.sampled_from(CONDICOES),
)
def test_prop16_nomeacao_distinta(seq_a, seq_b, cond_a, cond_b):
    na = nome_artefato("out", seq_a, cond_a, "atributos", "csv")
    nb = nome_artefato("out", seq_b, cond_b, "atributos", "csv")
    # Determinístico: mesmas entradas -> mesmo caminho.
    assert na == nome_artefato("out", seq_a, cond_a, "atributos", "csv")
    # Pares (sequência, condição) distintos -> caminhos distintos
    # (quando os slugs normalizados também diferem).
    from p2.repro import _slug

    if (_slug(seq_a), cond_a) != (_slug(seq_b), cond_b):
        assert na != nb


def test_prop16_contem_sequencia_e_condicao():
    n = nome_artefato("out", "video_oficial", "sr", "serie", "csv")
    assert "video_oficial" in n.name
    assert "sr" in n.name


# --- Property 17: idempotência do núcleo determinístico (Req 8.3) ---
@settings(max_examples=50, deadline=None)
@given(n=st.integers(1, 12), seed=st.integers(0, 10_000))
def test_prop17_idempotencia(n, seed):
    rng = np.random.default_rng(seed)
    det = {}
    mascaras = {}
    for f in range(n):
        if rng.random() < 0.25:
            det[f] = None
        else:
            u = float(rng.uniform(0, 50))
            v = float(rng.uniform(0, 50))
            det[f] = (u, v)
            m = np.zeros((60, 60), dtype=bool)
            x1, y1 = int(rng.integers(0, 20)), int(rng.integers(0, 20))
            m[y1 : y1 + 10, x1 : x1 + 10] = True
            mascaras[f] = m

    serie1 = serie_temporal("seq", det)
    serie2 = serie_temporal("seq", det)
    pd.testing.assert_frame_equal(serie1, serie2)

    attr1 = caracterizar_sequencia(mascaras)
    attr2 = caracterizar_sequencia(mascaras)
    pd.testing.assert_frame_equal(attr1, attr2)


def test_registrar_execucao_tem_campos(tmp_path):
    caminho = registrar_execucao(
        config={"conf": 0.25, "fator_sr": 2},
        caminho=tmp_path / "execucao.json",
        versoes_modelos={"sr": "EDSR_x2", "sam2": "facebook/sam2-hiera-tiny"},
    )
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    assert "gerado_em_utc" in dados
    assert dados["versoes_modelos"]["sr"] == "EDSR_x2"
    assert dados["config"]["conf"] == 0.25
