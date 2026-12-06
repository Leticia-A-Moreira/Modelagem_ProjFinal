"""Tipos de dados base do pipeline da Pessoa 2.

Define as estruturas que circulam entre os módulos: caixa de detecção (``Box``),
máscara binária (``Mask``) e os atributos visuais extraídos de uma máscara
(``Atributos``). Todas as medidas são aparentes (pixels ou proporções da imagem);
não há conversão para unidades físicas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Máscara binária H×W (dtype bool ou uint8 com 0/1).
Mask = np.ndarray


@dataclass(frozen=True)
class Box:
    """Caixa delimitadora em coordenadas de imagem.

    ``(x1, y1)`` é o canto superior-esquerdo e ``(x2, y2)`` o inferior-direito, com
    ``x2 >= x1`` e ``y2 >= y1``. ``conf`` é a confiança do detector em ``[0, 1]``.
    """

    x1: int
    y1: int
    x2: int
    y2: int
    conf: float = 1.0

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Caixa invalida: ({self.x1},{self.y1},{self.x2},{self.y2})"
            )

    @property
    def largura(self) -> int:
        return self.x2 - self.x1

    @property
    def altura(self) -> int:
        return self.y2 - self.y1

    def clip(self, largura_img: int, altura_img: int) -> "Box":
        """Recorta a caixa aos limites de uma imagem ``largura_img × altura_img``."""
        x1 = min(max(self.x1, 0), largura_img)
        y1 = min(max(self.y1, 0), altura_img)
        x2 = min(max(self.x2, 0), largura_img)
        y2 = min(max(self.y2, 0), altura_img)
        return Box(x1, y1, x2, y2, self.conf)


@dataclass(frozen=True)
class Atributos:
    """Atributos visuais aparentes extraídos de uma máscara (Cap. 7).

    Campos em pixels, exceto ``razao_wh`` (adimensional) e ``proporcao_imagem``
    (fração da área da imagem, em ``(0, 1]``).
    """

    area_px: int
    largura_px: int
    altura_px: int
    razao_wh: float
    centroide_u: float
    centroide_v: float
    orientacao_deg: float
    proporcao_imagem: float

    def as_dict(self) -> dict:
        return asdict(self)


# Colunas canônicas dos CSVs de saída (ordem estável para reprodutibilidade).
COLUNAS_ATRIBUTOS = [
    "area_px",
    "largura_px",
    "altura_px",
    "razao_wh",
    "centroide_u",
    "centroide_v",
    "orientacao_deg",
    "proporcao_imagem",
]

COLUNAS_TRANSFORMACOES = [
    "id_quadro",
    "tipo",
    "parametros",
    "arquivo_origem",
    "arquivo_saida",
]

COLUNAS_SERIE_TEMPORAL = [
    "sequencia",
    "frame",
    "tempo_relativo_s",
    "tem_deteccao",
    "centroide_u",
    "centroide_v",
    "delta_u",
    "delta_v",
]
