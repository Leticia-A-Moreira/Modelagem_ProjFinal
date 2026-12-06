"""Testes da segmentação SAM 2 (Task 5).

Cobre as Design Properties 6 e 7 com um stub determinístico de segmentador e o smoke
test 5.2 (carregamento real via transformers), pulado se a dependência não estiver
instalada.
"""

import importlib.util

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from p2.segment import SemDeteccao, segmentar_quadro
from p2.tipos import Box


class StubSegmenter:
    """Segmentador determinístico: devolve a máscara retangular da caixa."""

    def segment(self, img, box):
        h, w = img.shape[:2]
        c = box.clip(w, h)
        m = np.zeros((h, w), dtype=bool)
        m[c.y1 : c.y2, c.x1 : c.x2] = True
        return m


# Estratégia de caixas válidas dentro de uma imagem 64×64.
def _boxes(min_size, max_size):
    @st.composite
    def gen(draw):
        x1 = draw(st.integers(0, 50))
        y1 = draw(st.integers(0, 50))
        x2 = draw(st.integers(x1 + 1, 64))
        y2 = draw(st.integers(y1 + 1, 64))
        return Box(x1, y1, x2, y2, 0.9)

    return st.lists(gen(), min_size=min_size, max_size=max_size)


# --- Property 6: quadro sem caixa não gera máscara (Req 4.3) ---
def test_prop6_sem_caixa_sem_mascara():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    out = segmentar_quadro(img, [], StubSegmenter())
    assert isinstance(out, SemDeteccao)


# --- Property 7: uma máscara por caixa (Req 4.4) ---
@settings(max_examples=100, deadline=None)
@given(boxes=_boxes(1, 8))
def test_prop7_uma_mascara_por_caixa(boxes):
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    out = segmentar_quadro(img, boxes, StubSegmenter())
    assert isinstance(out, list)
    assert len(out) == len(boxes)
    for (box, mask), box_in in zip(out, boxes):
        assert box == box_in  # cada máscara referencia sua caixa de origem
        assert mask.shape == img.shape[:2]


# --- Smoke test 5.2: carregamento do SAM 2 via transformers (Req 4.2) ---
@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None
    or importlib.util.find_spec("torch") is None,
    reason="transformers/torch nao instalados",
)
def test_smoke_carrega_sam2():
    from p2.segment import SAM2Segmenter

    seg = SAM2Segmenter()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = seg.segment(img, Box(10, 10, 40, 40, 0.9))
    assert mask.shape == (64, 64)
    assert mask.dtype == bool
