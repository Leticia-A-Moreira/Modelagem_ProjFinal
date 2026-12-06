"""Testes da super-resolução e controle bicúbico (Task 3).

Cobre a Design Property 4 e o example test 3.3. Os pesos EDSR_x2 são baixados uma vez
por sessão; se o download falhar (sem rede), os testes que precisam do modelo real são
pulados, mas o teste de erro de pesos ausentes roda sempre.
"""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.preprocess import PesosSRIndisponiveis, ampliar_bicubico
from p2.sr import EDSRModel, baixar_pesos_edsr_x2

PESOS = Path("resultados/pesos/EDSR_x2.pb")


@pytest.fixture(scope="session")
def edsr_model():
    if not PESOS.exists():
        try:
            baixar_pesos_edsr_x2(PESOS)
        except Exception as exc:  # sem rede
            pytest.skip(f"Nao foi possivel obter os pesos EDSR_x2: {exc}")
    return EDSRModel(PESOS)


# --- Property 4: ampliação dobra as dimensões (Req 2.1, 2.2) ---
@settings(max_examples=100, deadline=None)
@given(
    h=st.integers(min_value=4, max_value=40),
    w=st.integers(min_value=4, max_value=40),
)
def test_prop4_dimensoes_dobram(edsr_model, h, w):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    out_sr = edsr_model.upscale(img)
    out_bic = ampliar_bicubico(img, fator=2)
    assert out_sr.shape[:2] == (2 * h, 2 * w)
    assert out_bic.shape[:2] == (2 * h, 2 * w)
    assert out_sr.shape[:2] == out_bic.shape[:2]


# --- Example test 3.3: pesos ausentes geram erro explícito (Req 2.3) ---
def test_pesos_ausentes_levanta(tmp_path):
    inexistente = tmp_path / "nao_existe_EDSR_x2.pb"
    with pytest.raises(PesosSRIndisponiveis) as info:
        EDSRModel(inexistente)
    assert "EDSR_x2" in str(info.value)
