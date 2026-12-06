"""Segmentação assistida por SAM 2 (Cap. 7).

Orquestra a geração de máscaras a partir das caixas YOLO: uma máscara por caixa, com
registro de quadros sem detecção. A lógica de orquestração (``segmentar_quadro``) é
pura e opera sobre qualquer objeto que cumpra a interface ``Segmenter``, permitindo
testes com stubs. ``SAM2Segmenter`` é o adaptador real sobre a biblioteca
``transformers`` (import preguiçoso).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from p2.tipos import Box, Mask


class Segmenter(Protocol):
    """Interface de um segmentador por prompt de caixa."""

    def segment(self, img: np.ndarray, box: Box) -> Mask:
        ...


@dataclass(frozen=True)
class SemDeteccao:
    """Marca de quadro sem detecção (nenhuma caixa acima do limiar)."""

    motivo: str = "sem_caixa"


def segmentar_quadro(
    img: np.ndarray,
    boxes: list[Box],
    segmenter: Segmenter,
) -> list[tuple[Box, Mask]] | SemDeteccao:
    """Gera uma máscara por caixa usando o segmentador (Req 4.1, 4.3, 4.4).

    Devolve uma lista de pares ``(caixa, máscara)`` preservando a ordem das caixas, ou
    :class:`SemDeteccao` quando ``boxes`` está vazio. Cada máscara referencia sua caixa
    de origem pela posição no par.
    """
    if not boxes:
        return SemDeteccao()
    pares: list[tuple[Box, Mask]] = []
    for box in boxes:
        mask = segmenter.segment(img, box)
        pares.append((box, mask))
    return pares


class SAM2Segmenter:
    """Adaptador sobre o SAM 2 da biblioteca ``transformers`` (Req 4.1, 4.2).

    Carrega modelo e processor a partir de um identificador da Hugging Face e gera uma
    máscara binária para a caixa fornecida como prompt.
    """

    def __init__(self, model_id: str = "facebook/sam2-hiera-tiny", device: str = "cpu"):
        import torch  # import preguiçoso
        from transformers import Sam2Model, Sam2Processor

        self._torch = torch
        self._device = device
        self._processor = Sam2Processor.from_pretrained(model_id)
        self._model = Sam2Model.from_pretrained(model_id).to(device).eval()

    def segment(self, img: np.ndarray, box: Box) -> Mask:
        torch = self._torch
        caixa = box.clip(img.shape[1], img.shape[0])
        input_boxes = [[[caixa.x1, caixa.y1, caixa.x2, caixa.y2]]]
        inputs = self._processor(
            images=img, input_boxes=input_boxes, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=False)
        masks = self._processor.post_process_masks(
            outputs.pred_masks, inputs["original_sizes"]
        )
        mask = masks[0][0].squeeze().cpu().numpy().astype(bool)
        return mask
