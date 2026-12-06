"""Checkpoint B: roda o pipeline completo sobre um vídeo real.

O vídeo oficial (``Video OFC.mp4``) e os pesos YOLO (``best.pt``) estão como stubs de
2 bytes neste repositório (não resolvidos). Para validar o pipeline ponta a ponta, este
runner usa, por padrão, um vídeo de treino real e um detector YOLO genérico
(``yolov8n.pt``, baixado pelo ultralytics) no lugar do ``best.pt``. Quando os arquivos
reais estiverem disponíveis, basta apontar ``--video`` e ``--pesos`` para eles.

Uso:
    python scripts/checkpoint_b.py                # ensaio com vídeo de treino
    python scripts/checkpoint_b.py --oficial      # tenta Video OFC.mp4 + best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from p2.pipeline import ConfigPipeline, executar
from p2.segment import SAM2Segmenter
from p2.tipos import Box

BASE = Path(__file__).resolve().parent.parent


class YoloGenerico:
    """Detector YOLO genérico (yolov8n) para o ensaio, no lugar do best.pt stub.

    Devolve as caixas de qualquer objeto detectado; serve apenas para exercitar o
    pipeline real de detecção -> SAM 2 -> temporal sobre vídeo real.
    """

    def __init__(self):
        from ultralytics import YOLO

        self._m = YOLO("yolov8n.pt")

    def detect(self, img, conf=0.25):
        res = self._m.predict(source=img, conf=conf, verbose=False)
        caixas = []
        for r in res:
            if r.boxes is None:
                continue
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                c = float(b.conf[0]) if b.conf is not None else 1.0
                caixas.append(Box(int(x1), int(y1), int(x2), int(y2), c))
        return caixas


class CaixaCentralDetector:
    """Fallback sem rede: uma caixa central fixa (garante detecção no ensaio)."""

    def detect(self, img, conf=0.25):
        h, w = img.shape[:2]
        return [Box(w // 4, h // 4, 3 * w // 4, 3 * h // 4, 0.9)]


def reduzir_video(origem: Path, destino: Path, lado_max: int = 240, n: int = 6, passo: int = 15) -> Path:
    """Cria um vídeo reduzido (poucos quadros, menor resolução) para o ensaio no CPU."""
    cap = cv2.VideoCapture(str(origem))
    quadros = []
    idx = 0
    while len(quadros) < n:
        ok, f = cap.read()
        if not ok:
            break
        if idx % passo == 0:
            h, w = f.shape[:2]
            escala = lado_max / max(h, w)
            if escala < 1:
                f = cv2.resize(f, (int(w * escala), int(h * escala)))
            quadros.append(f)
        idx += 1
    cap.release()
    if not quadros:
        raise RuntimeError(f"Sem quadros em {origem}")
    h, w = quadros[0].shape[:2]
    destino.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for f in quadros:
        wr.write(f)
    wr.release()
    return destino


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oficial", action="store_true")
    ap.add_argument(
        "--caixa-central",
        action="store_true",
        help="Usa um detector de caixa central (exercita SAM 2 + temporal sem o YOLO treinado).",
    )
    args = ap.parse_args()

    if args.oficial:
        video = BASE / "dados" / "videos" / "Video OFC.mp4"
        sequencia = "video_oficial_rpbc"
    else:
        video = BASE / "dados" / "videos" / "videoTREINO1.mp4"
        sequencia = "ensaio_treino1"

    if video.stat().st_size < 1000:
        print(f"AVISO: {video.name} e um stub ({video.stat().st_size} bytes). "
              f"Rode sem --oficial ou forneca o arquivo real.")
        if args.oficial:
            return

    # Vídeo reduzido para manter o SAM 2 viável no CPU.
    reduzido = reduzir_video(video, BASE / "resultados" / "ensaio" / "reduzido.mp4")

    # Detector: caixa central (exercita SAM 2 + temporal), YOLO genérico, ou fallback.
    if args.caixa_central:
        detector = CaixaCentralDetector()
        print("[det] caixa central (exercita SAM 2 + temporal)")
    else:
        try:
            detector = YoloGenerico()
            print("[det] YOLO generico (yolov8n)")
        except Exception as exc:
            detector = CaixaCentralDetector()
            print(f"[det] fallback caixa central ({exc})")

    segmenter = SAM2Segmenter()
    print("[seg] SAM 2 carregado")

    cfg = ConfigPipeline(
        sequencia=sequencia,
        video=reduzido,
        dir_saida=BASE / "resultados" / "ensaio",
        passo_quadros=1,  # o vídeo reduzido já está amostrado
        conf=0.25,
        metodo_entrada="original",
        versoes_modelos={"sam2": "facebook/sam2-hiera-tiny", "detector": "yolov8n/stub"},
    )
    res = executar(cfg, detector, segmenter)

    print("\n=== CHECKPOINT B ===")
    print(f"quadros processados : {res['n_quadros']}")
    print(f"quadros com deteccao: {res['n_deteccoes']}")
    print(f"atributos CSV       : {res['atributos_csv'].name}")
    print(f"serie temporal CSV  : {res['serie_csv'].name}")
    print(f"video rastreado     : {res['video'].name}")
    print(f"transformacoes      : {res['transformacoes'].name}")
    print(f"execucao            : {res['execucao'].name}")
    print("\nSerie temporal (head):")
    print(res["df_serie"].to_string(index=False))
    print("\nCHECKPOINT B OK: pipeline completo rodou sobre video real.")


if __name__ == "__main__":
    main()
