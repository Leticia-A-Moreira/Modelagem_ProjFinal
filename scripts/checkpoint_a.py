"""Checkpoint A: ensaio ponta-a-ponta SR -> (caixa) -> SAM 2 -> atributos.

Usa um quadro real de um vídeo de treino (o vídeo oficial e os pesos YOLO são stubs
LFS não resolvidos neste ambiente). A caixa é fornecida manualmente no lugar do YOLO,
cuja fronteira já é testada separadamente. Confirma que os blocos compõem sobre uma
imagem real.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from p2.characterize import medir_mascara
from p2.preprocess import ampliar_bicubico
from p2.segment import SAM2Segmenter, segmentar_quadro
from p2.sr import EDSRModel
from p2.tipos import Box

BASE = Path(__file__).resolve().parent.parent
VIDEO = BASE / "dados" / "videos" / "videoTREINO1.mp4"
PESOS_SR = BASE / "resultados" / "pesos" / "EDSR_x2.pb"


def ler_primeiro_quadro(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Nao consegui ler quadro de {video}")
    return frame


def main() -> None:
    frame = ler_primeiro_quadro(VIDEO)
    h, w = frame.shape[:2]
    print(f"[1] Quadro real: {w}x{h}")

    # Para manter o SAM 2 rápido no CPU, trabalha num recorte central reduzido.
    lado = min(h, w, 256)
    y0 = (h - lado) // 2
    x0 = (w - lado) // 2
    recorte = frame[y0 : y0 + lado, x0 : x0 + lado]
    print(f"[1] Recorte central: {recorte.shape[1]}x{recorte.shape[0]}")

    # SR vs bicúbico.
    sr = EDSRModel(PESOS_SR)
    out_sr = sr.upscale(recorte)
    out_bic = ampliar_bicubico(recorte, 2)
    print(f"[2] SR: {out_sr.shape[:2][::-1]}  Bicubico: {out_bic.shape[:2][::-1]}")
    assert out_sr.shape == out_bic.shape

    # Caixa central (no lugar do YOLO) e segmentação SAM 2.
    box = Box(lado // 4, lado // 4, 3 * lado // 4, 3 * lado // 4, 0.9)
    segmenter = SAM2Segmenter()
    pares = segmentar_quadro(recorte, [box], segmenter)
    assert isinstance(pares, list) and len(pares) == 1
    _, mask = pares[0]
    print(f"[3] Mascara SAM 2: {int(mask.sum())} pixels de {mask.size}")

    # Atributos.
    attr = medir_mascara(mask)
    assert attr is not None
    print("[4] Atributos:")
    for k, v in attr.as_dict().items():
        print(f"      {k} = {v}")

    print("\nCHECKPOINT A OK: SR -> caixa -> SAM 2 -> atributos compoem.")


if __name__ == "__main__":
    main()
