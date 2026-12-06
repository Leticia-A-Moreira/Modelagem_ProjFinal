"""Testes da comparação com vs. sem SR (Task 9).

Integration test 9.2 (pipeline nas três condições) e example test 9.3 (colunas por
condição). Usa stubs determinísticos para detector e segmenter, e o EDSR real (ou um
stub de SR se os pesos não estiverem disponíveis), mantendo o teste rápido e sem
depender dos pesos YOLO (stubs LFS neste ambiente).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p2.compare import CONDICOES, COLUNAS_COMPARATIVO, comparar_sr
from p2.sr import EDSRModel, baixar_pesos_edsr_x2
from p2.tipos import Box

PESOS = Path("resultados/pesos/EDSR_x2.pb")


class DetectorStub:
    """Detecta uma caixa central proporcional ao tamanho da imagem."""

    def detect(self, img, conf=0.25):
        h, w = img.shape[:2]
        return [Box(w // 4, h // 4, 3 * w // 4, 3 * h // 4, 0.8)]


class SegmenterStub:
    def segment(self, img, box):
        h, w = img.shape[:2]
        c = box.clip(w, h)
        m = np.zeros((h, w), dtype=bool)
        m[c.y1 : c.y2, c.x1 : c.x2] = True
        return m


class SRStub:
    nome = "sr_stub"

    def upscale(self, img):
        import cv2

        h, w = img.shape[:2]
        return cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def sr_model():
    if not PESOS.exists():
        try:
            baixar_pesos_edsr_x2(PESOS)
        except Exception:
            return SRStub()
    try:
        return EDSRModel(PESOS)
    except Exception:
        return SRStub()


def test_92_pipeline_tres_condicoes(sr_model):
    rng = np.random.default_rng(0)
    quadros = {i: rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8) for i in range(2)}
    df = comparar_sr(quadros, DetectorStub(), SegmenterStub(), sr_model)
    # Uma linha por (quadro, condição).
    assert len(df) == len(quadros) * len(CONDICOES)
    # As três condições aparecem para cada quadro.
    for frame in quadros:
        conds = set(df[df["frame"] == frame]["condicao"])
        assert conds == set(CONDICOES)
    # Todas as condições produziram detecção e área de máscara.
    assert (df["n_deteccoes"] > 0).all()
    assert df["area_mascara_px"].notna().all()


def test_93_colunas_por_condicao(sr_model):
    quadros = {0: np.zeros((20, 20, 3), dtype=np.uint8)}
    df = comparar_sr(quadros, DetectorStub(), SegmenterStub(), sr_model)
    assert list(df.columns) == COLUNAS_COMPARATIVO
    # Colunas de métrica presentes para todas as condições.
    for cond in CONDICOES:
        sub = df[df["condicao"] == cond]
        assert len(sub) == 1
        assert {"n_deteccoes", "conf_media", "area_mascara_px", "proporcao_imagem"} <= set(sub.columns)
