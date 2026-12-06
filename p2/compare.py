"""Comparação com vs. sem super-resolução (Cap. 5).

Avalia detecção e segmentação em três condições sobre os mesmos quadros de teste:
original, ampliado por controle bicúbico e ampliado pelo modelo de SR. Produz uma
tabela com métricas comparáveis por condição (Req 3.1, 3.2). A avaliação deve receber
apenas quadros de teste (Req 3.3 é garantida por ``detect.filtrar_teste`` a montante).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from p2.characterize import medir_mascara
from p2.preprocess import ampliar_bicubico
from p2.segment import SemDeteccao, segmentar_quadro

CONDICOES = ("original", "bicubico", "sr")

# Colunas da tabela comparativa (métricas por quadro e condição).
COLUNAS_COMPARATIVO = [
    "frame",
    "condicao",
    "n_deteccoes",
    "conf_media",
    "area_mascara_px",
    "proporcao_imagem",
]


def _preparar(img: np.ndarray, condicao: str, sr_model) -> np.ndarray:
    if condicao == "original":
        return img
    if condicao == "bicubico":
        return ampliar_bicubico(img, 2)
    if condicao == "sr":
        return sr_model.upscale(img)
    raise ValueError(f"Condicao desconhecida: {condicao!r}")


def comparar_sr(
    quadros_teste: dict[int, np.ndarray],
    detector,
    segmenter,
    sr_model,
    conf: float = 0.25,
) -> pd.DataFrame:
    """Compara as três condições sobre os quadros de teste (Req 3.1, 3.2).

    Para cada quadro e cada condição em :data:`CONDICOES`, roda o detector e, se houver
    caixa, segmenta a de maior confiança e mede a área da máscara. Devolve uma linha
    por (quadro, condição) com métricas comparáveis.
    """
    linhas = []
    for frame in sorted(quadros_teste):
        img = quadros_teste[frame]
        for cond in CONDICOES:
            entrada = _preparar(img, cond, sr_model)
            boxes = detector.detect(entrada, conf=conf)
            n_det = len(boxes)
            conf_media = float(np.mean([b.conf for b in boxes])) if boxes else np.nan

            area = np.nan
            proporcao = np.nan
            if boxes:
                melhor = max(boxes, key=lambda b: b.conf)
                res = segmentar_quadro(entrada, [melhor], segmenter)
                if not isinstance(res, SemDeteccao):
                    _, mask = res[0]
                    attr = medir_mascara(mask)
                    if attr is not None:
                        area = attr.area_px
                        proporcao = attr.proporcao_imagem

            linhas.append(
                {
                    "frame": int(frame),
                    "condicao": cond,
                    "n_deteccoes": n_det,
                    "conf_media": conf_media,
                    "area_mascara_px": area,
                    "proporcao_imagem": proporcao,
                }
            )
    return pd.DataFrame(linhas, columns=COLUNAS_COMPARATIVO)
