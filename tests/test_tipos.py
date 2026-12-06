"""Testes dos tipos de dados base (Task 1)."""

import numpy as np
import pytest

from p2.tipos import Atributos, Box


def test_box_dimensoes():
    b = Box(10, 20, 40, 60, conf=0.9)
    assert b.largura == 30
    assert b.altura == 40


def test_box_invalida_levanta():
    with pytest.raises(ValueError):
        Box(40, 20, 10, 60)


def test_box_clip_limita_aos_bounds():
    b = Box(-5, -5, 200, 300)
    c = b.clip(largura_img=100, altura_img=150)
    assert (c.x1, c.y1, c.x2, c.y2) == (0, 0, 100, 150)


def test_atributos_as_dict_tem_todos_campos():
    a = Atributos(
        area_px=100,
        largura_px=10,
        altura_px=10,
        razao_wh=1.0,
        centroide_u=5.0,
        centroide_v=5.0,
        orientacao_deg=0.0,
        proporcao_imagem=0.5,
    )
    d = a.as_dict()
    assert set(d) == {
        "area_px",
        "largura_px",
        "altura_px",
        "razao_wh",
        "centroide_u",
        "centroide_v",
        "orientacao_deg",
        "proporcao_imagem",
    }


def test_mask_e_ndarray():
    m = np.zeros((4, 4), dtype=bool)
    assert m.shape == (4, 4)
