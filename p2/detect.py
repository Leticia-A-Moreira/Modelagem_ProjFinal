"""Fronteira com o detector YOLO da Pessoa 1.

Expõe a seleção de quadros de teste (``filtrar_teste``, lógica pura) e um adaptador
``YoloDetector`` sobre ``ultralytics.YOLO`` que devolve caixas no formato ``Box``. O
import de ``ultralytics`` é preguiçoso, de modo que a lógica pura possa ser testada sem
as dependências pesadas instaladas.
"""

from __future__ import annotations

import os
from typing import Protocol

import pandas as pd

from p2.tipos import Box


class Detector(Protocol):
    """Interface de um detector que devolve caixas para uma imagem."""

    def detect(self, img, conf: float) -> list[Box]:
        ...


def filtrar_teste(inventario: pd.DataFrame) -> pd.DataFrame:
    """Seleciona apenas os quadros com ``papel == 'teste'`` (Req 3.3).

    Mantém a ordem original e todas as colunas. Comparação case-insensitive e tolerante
    a espaços para absorver variações do inventário.
    """
    if "papel" not in inventario.columns:
        raise ValueError("Inventario sem coluna 'papel'.")
    papel = inventario["papel"].astype(str).str.strip().str.lower()
    return inventario[papel == "teste"].reset_index(drop=True)


class YoloDetector:
    """Adaptador sobre ``ultralytics.YOLO`` (Req 3.1, fronteira).

    Carrega os pesos ``best.pt`` da Pessoa 1 e converte a saída em ``list[Box]``.
    """

    def __init__(self, caminho_pesos: str | os.PathLike):
        from ultralytics import YOLO  # import preguiçoso

        self._model = YOLO(str(caminho_pesos))

    def detect(self, img, conf: float = 0.25) -> list[Box]:
        resultados = self._model.predict(source=img, conf=conf, verbose=False)
        caixas: list[Box] = []
        for res in resultados:
            if res.boxes is None:
                continue
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                c = float(b.conf[0]) if b.conf is not None else 1.0
                caixas.append(
                    Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), c)
                )
        return caixas
