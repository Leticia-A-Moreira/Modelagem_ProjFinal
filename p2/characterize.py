"""Caracterização visual das máscaras (Cap. 7).

Extrai atributos aparentes de uma máscara: área em pixels, largura/altura da caixa
envolvente, razão largura/altura, centroide (centro de massa), orientação principal
(via momentos centrais) e proporção da imagem ocupada. Máscara vazia resulta em
``None`` (quadro sem detecção). Nenhuma conversão para unidades físicas.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from p2.tipos import COLUNAS_ATRIBUTOS, Atributos, Mask


def _orientacao_deg(mask_bool: np.ndarray, cu: float, cv: float) -> float:
    """Orientação principal aproximada em graus a partir dos momentos centrais.

    Devolve o ângulo do eixo maior em relação ao eixo x da imagem, em (-90, 90].
    """
    ys, xs = np.nonzero(mask_bool)
    x = xs.astype(np.float64) - cu
    y = ys.astype(np.float64) - cv
    n = x.size
    mu20 = np.sum(x * x) / n
    mu02 = np.sum(y * y) / n
    mu11 = np.sum(x * y) / n
    # Ângulo do eixo principal (orientação de uma distribuição 2D).
    theta = 0.5 * math.atan2(2.0 * mu11, (mu20 - mu02))
    return math.degrees(theta)


def medir_mascara(mask: Mask) -> Atributos | None:
    """Calcula os atributos visuais de uma máscara (Req 5.1, 5.2, 5.4).

    Retorna ``None`` se a máscara estiver vazia (nenhum pixel marcado).
    """
    mask_bool = np.asarray(mask).astype(bool)
    if mask_bool.ndim != 2:
        raise ValueError("Mascara deve ser 2D (H×W).")

    area = int(mask_bool.sum())
    if area == 0:
        return None

    h_img, w_img = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    largura = x2 - x1 + 1
    altura = y2 - y1 + 1

    cu = float(xs.mean())
    cv = float(ys.mean())
    orientacao = _orientacao_deg(mask_bool, cu, cv)
    proporcao = area / float(h_img * w_img)

    return Atributos(
        area_px=area,
        largura_px=largura,
        altura_px=altura,
        razao_wh=largura / altura,
        centroide_u=cu,
        centroide_v=cv,
        orientacao_deg=orientacao,
        proporcao_imagem=proporcao,
    )


def caracterizar_sequencia(
    mascaras_por_quadro: dict[int, Mask],
) -> pd.DataFrame:
    """Mede os atributos de cada quadro com máscara não vazia (Req 5.3).

    ``mascaras_por_quadro`` mapeia número do quadro -> máscara. Quadros com máscara
    vazia são omitidos do resultado (são registrados como sem detecção em outro lugar).
    O resultado tem uma linha por quadro com máscara não vazia, com a coluna ``frame``
    e as colunas de atributos.
    """
    linhas = []
    for frame in sorted(mascaras_por_quadro):
        attr = medir_mascara(mascaras_por_quadro[frame])
        if attr is None:
            continue
        d = {"frame": int(frame)}
        d.update(attr.as_dict())
        linhas.append(d)
    colunas = ["frame", *COLUNAS_ATRIBUTOS]
    return pd.DataFrame(linhas, columns=colunas)


def exportar_atributos(df: pd.DataFrame, caminho: str | os.PathLike) -> Path:
    """Exporta os atributos por quadro em CSV (Req 5.3)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)
    return caminho
