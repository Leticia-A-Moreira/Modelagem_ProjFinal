"""Orquestração do pipeline da Pessoa 2 (Cap. 5, 7 e 8).

Encadeia, sobre uma sequência de vídeo: super-resolução (comparativo com vs. sem SR),
detecção YOLO, segmentação SAM 2, caracterização visual e análise temporal, gerando os
CSVs (transformações, atributos, série temporal), a tabela comparativa de SR, o vídeo
rastreado e o registro de execução.

Projetado para rodar tanto no vídeo oficial (``Video OFC.mp4`` + ``best.pt``) quanto em
um vídeo de substituição para ensaio, e com detector/segmentador reais ou injetados
(stubs) para teste.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from p2.characterize import caracterizar_sequencia, exportar_atributos, medir_mascara
from p2.compare import comparar_sr
from p2.preprocess import preparar_quadro
from p2.repro import nome_artefato, registrar_execucao
from p2.segment import SemDeteccao, segmentar_quadro
from p2.temporal import (
    centroide_de_mascara,
    exportar_serie,
    exportar_video,
    serie_temporal,
)


@dataclass
class ConfigPipeline:
    sequencia: str
    video: Path
    dir_saida: Path
    fps: float = 30.0
    passo_quadros: int = 15  # amostragem temporal (como no inventário da Pessoa 1)
    max_quadros: int | None = None
    conf: float = 0.25
    metodo_entrada: str = "original"  # original | bicubico | sr
    lado_max: int | None = None  # redimensiona o maior lado antes de processar (CPU)
    versoes_modelos: dict = field(default_factory=dict)


def ler_quadros(
    video: Path,
    passo: int,
    max_quadros: int | None,
    lado_max: int | None = None,
) -> dict[int, np.ndarray]:
    """Lê quadros amostrados a cada ``passo`` do vídeo.

    Se ``lado_max`` for dado, redimensiona quadros maiores para que o maior lado seja
    ``lado_max`` (mantém a SR e o SAM 2 viáveis no CPU).
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Nao consegui abrir o video: {video}")
    quadros: dict[int, np.ndarray] = {}
    idx = 0
    lidos = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % passo == 0:
            if lado_max is not None:
                h, w = frame.shape[:2]
                escala = lado_max / max(h, w)
                if escala < 1:
                    frame = cv2.resize(frame, (int(w * escala), int(h * escala)))
            quadros[idx] = frame
            lidos += 1
            if max_quadros is not None and lidos >= max_quadros:
                break
        idx += 1
    cap.release()
    return quadros


def executar(
    cfg: ConfigPipeline,
    detector,
    segmenter,
    sr_model=None,
) -> dict:
    """Roda o pipeline completo e grava os artefatos (Req 3.1, 5.3, 7.1, 7.2, 8.1)."""
    cfg.dir_saida.mkdir(parents=True, exist_ok=True)
    log_transf = cfg.dir_saida / "transformacoes.csv"

    quadros = ler_quadros(cfg.video, cfg.passo_quadros, cfg.max_quadros, cfg.lado_max)
    if not quadros:
        raise RuntimeError("Nenhum quadro lido do video.")

    # Entradas de trabalho conforme o método escolhido (loga a transformação).
    entradas: dict[int, np.ndarray] = {}
    for frame, img in quadros.items():
        saida, _ = preparar_quadro(
            img, f"{cfg.sequencia}_{frame:06d}", log_transf, cfg.metodo_entrada,
            cfg.dir_saida / "quadros", sr_model=sr_model,
        )
        entradas[frame] = saida

    # Detecção + segmentação + centroides por quadro.
    mascaras: dict[int, np.ndarray] = {}
    centroides: dict[int, tuple[float, float] | None] = {}
    for frame in sorted(entradas):
        img = entradas[frame]
        boxes = detector.detect(img, conf=cfg.conf)
        res = segmentar_quadro(img, boxes, segmenter)
        if isinstance(res, SemDeteccao):
            centroides[frame] = None
            continue
        melhor = max(res, key=lambda par: par[0].conf)
        _, mask = melhor
        mascaras[frame] = mask
        centroides[frame] = centroide_de_mascara(mask)

    # Atributos por quadro.
    df_attr = caracterizar_sequencia(mascaras)
    caminho_attr = nome_artefato(
        cfg.dir_saida, cfg.sequencia, cfg.metodo_entrada, "atributos", "csv"
    )
    exportar_atributos(df_attr, caminho_attr)

    # Série temporal.
    tempos = {f: f / cfg.fps for f in quadros}
    df_serie = serie_temporal(cfg.sequencia, centroides, tempos)
    caminho_serie = nome_artefato(
        cfg.dir_saida, cfg.sequencia, cfg.metodo_entrada, "serie", "csv"
    )
    exportar_serie(df_serie, caminho_serie)

    # Vídeo rastreado (sobre as entradas de trabalho).
    frames_ord = sorted(entradas)
    caminho_video = nome_artefato(
        cfg.dir_saida, cfg.sequencia, cfg.metodo_entrada, "rastreado", "mp4"
    )
    exportar_video(
        [entradas[f] for f in frames_ord],
        [mascaras.get(f) for f in frames_ord],
        [centroides.get(f) for f in frames_ord],
        caminho_video,
        fps=cfg.fps,
    )

    # Registro de execução.
    caminho_exec = cfg.dir_saida / "execucao.json"
    registrar_execucao(
        config={
            "sequencia": cfg.sequencia,
            "video": str(cfg.video),
            "passo_quadros": cfg.passo_quadros,
            "conf": cfg.conf,
            "metodo_entrada": cfg.metodo_entrada,
        },
        caminho=caminho_exec,
        versoes_modelos=cfg.versoes_modelos,
    )

    return {
        "n_quadros": len(quadros),
        "n_deteccoes": len(mascaras),
        "atributos_csv": caminho_attr,
        "serie_csv": caminho_serie,
        "video": caminho_video,
        "execucao": caminho_exec,
        "transformacoes": log_transf,
        "df_atributos": df_attr,
        "df_serie": df_serie,
    }


def executar_comparativo_sr(
    cfg: ConfigPipeline, detector, segmenter, sr_model
) -> pd.DataFrame:
    """Gera a tabela comparativa com vs. sem SR nos quadros amostrados (Req 3.1)."""
    quadros = ler_quadros(cfg.video, cfg.passo_quadros, cfg.max_quadros, cfg.lado_max)
    df = comparar_sr(quadros, detector, segmenter, sr_model, conf=cfg.conf)
    caminho = nome_artefato(cfg.dir_saida, cfg.sequencia, "todas", "comparativo_sr", "csv")
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)
    return df
