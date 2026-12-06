"""Smoke test do vídeo rastreado (Task 8, Req 7.1)."""

import cv2
import numpy as np

from p2.temporal import exportar_video


def test_smoke_video_contagem_quadros(tmp_path):
    n = 10
    h, w = 48, 64
    quadros = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(n)]
    mascaras = []
    centroides = []
    for i in range(n):
        if i % 3 == 0:  # alguns quadros sem detecção
            mascaras.append(None)
            centroides.append(None)
        else:
            m = np.zeros((h, w), dtype=bool)
            m[10:20, 10 + i : 20 + i] = True
            mascaras.append(m)
            centroides.append((15.0 + i, 15.0))

    saida = exportar_video(quadros, mascaras, centroides, tmp_path / "rastreado.mp4", fps=30)
    assert saida.exists()

    cap = cv2.VideoCapture(str(saida))
    contagem = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Fallback: conta lendo, caso o backend não reporte o total.
    if contagem <= 0:
        contagem = 0
        while cap.read()[0]:
            contagem += 1
    cap.release()
    assert contagem == n
