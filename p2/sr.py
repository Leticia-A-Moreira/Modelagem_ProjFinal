"""Super-resolução EDSR 2× (Cap. 5).

Define a interface ``SRModel`` e a implementação ``EDSRModel`` sobre o módulo
``dnn_superres`` do OpenCV. Os pesos EDSR_x2 (arquivo ``.pb``) são carregados de um
caminho local; se o arquivo não existir, ``EDSRModel`` lança ``PesosSRIndisponiveis``
(Req 2.3). Um helper opcional baixa os pesos oficiais do repositório do OpenCV.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np
from cv2 import dnn_superres

from p2.preprocess import PesosSRIndisponiveis

# Pesos EDSR_x2 oficiais mantidos no repositório de contribuição do OpenCV.
URL_EDSR_X2 = (
    "https://github.com/Saafke/EDSR_Tensorflow/raw/master/models/EDSR_x2.pb"
)


def _caminho_ascii(caminho: Path) -> str:
    """Devolve um caminho que o leitor C++ do OpenCV consegue abrir.

    O ``readModel`` do OpenCV falha com caminhos que contêm caracteres não-ASCII no
    Windows. Se o caminho tiver algum, copia os pesos para um arquivo temporário de
    caminho puramente ASCII e devolve esse caminho; caso contrário devolve o original.
    """
    texto = str(caminho)
    if texto.isascii():
        return texto
    import shutil
    import tempfile

    destino = Path(tempfile.gettempdir()) / f"edsr_x2_{abs(hash(texto))}.pb"
    if not destino.exists():
        shutil.copy2(caminho, destino)
    return str(destino)


class SRModel(Protocol):
    """Interface de um modelo de super-resolução por fator fixo."""

    nome: str

    def upscale(self, img: np.ndarray) -> np.ndarray:
        ...


def baixar_pesos_edsr_x2(destino: str | os.PathLike) -> Path:
    """Baixa os pesos EDSR_x2 para ``destino`` se ainda não existirem."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not destino.exists():
        urllib.request.urlretrieve(URL_EDSR_X2, destino)
    return destino


class EDSRModel:
    """Super-resolução EDSR fator 2× via ``cv2.dnn_superres`` (Req 2.1).

    ``caminho_pesos`` deve apontar para um arquivo ``EDSR_x2.pb``. A ausência do
    arquivo levanta ``PesosSRIndisponiveis`` já no construtor, com mensagem explícita.
    """

    nome = "EDSR_x2"
    fator = 2

    def __init__(self, caminho_pesos: str | os.PathLike):
        caminho = Path(caminho_pesos)
        if not caminho.exists():
            raise PesosSRIndisponiveis(
                f"Pesos EDSR_x2 nao encontrados em {caminho}. "
                f"Baixe com baixar_pesos_edsr_x2(...) antes de usar o modelo."
            )
        self._sr = dnn_superres.DnnSuperResImpl_create()
        self._sr.readModel(_caminho_ascii(caminho))
        self._sr.setModel("edsr", self.fator)

    def upscale(self, img: np.ndarray) -> np.ndarray:
        """Amplia ``img`` por fator 2× (Req 2.1)."""
        return self._sr.upsample(img)
