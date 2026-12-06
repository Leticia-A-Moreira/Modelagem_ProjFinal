"""Análise temporal e deslocamento aparente (Cap. 8).

Associa detecções entre quadros consecutivos, calcula o deslocamento aparente do
centroide ``Δc_t = c_{t+1} − c_t`` (em pixels) e monta a série temporal por quadro,
marcando quadros sem detecção e sem interpolar através de lacunas. O deslocamento é
sempre uma medida em pixels na imagem, distinta de velocidade física e de trajetória
prevista por modelo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from p2.tipos import COLUNAS_SERIE_TEMPORAL, Mask


@dataclass(frozen=True)
class Deteccao:
    """Centroide de uma pluma em um quadro."""

    frame: int
    u: float
    v: float


def centroide_de_mascara(mask: Mask) -> tuple[float, float] | None:
    """Centro de massa (u, v) de uma máscara, ou ``None`` se vazia."""
    m = np.asarray(mask).astype(bool)
    if m.sum() == 0:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def associar(
    centroides_t: list[tuple[float, float]],
    centroides_t1: list[tuple[float, float]],
    limiar: float = float("inf"),
) -> list[tuple[int, int]]:
    """Associa centroides entre dois quadros por vizinho mais próximo (Req 6.1).

    Emparelhamento guloso: a cada passo liga o par (i, j) de menor distância ainda
    disponível, desde que a distância seja ``<= limiar``. Devolve a lista de pares de
    índices ``(i, j)``.
    """
    if not centroides_t or not centroides_t1:
        return []
    a = np.asarray(centroides_t, dtype=float)
    b = np.asarray(centroides_t1, dtype=float)
    # Matriz de distâncias euclidianas.
    dists = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    pares: list[tuple[int, int]] = []
    usados_i: set[int] = set()
    usados_j: set[int] = set()
    # Ordena todos os pares por distância crescente.
    ordem = np.dstack(np.unravel_index(np.argsort(dists, axis=None), dists.shape))[0]
    for i, j in ordem:
        i, j = int(i), int(j)
        if i in usados_i or j in usados_j:
            continue
        if dists[i, j] > limiar:
            continue
        pares.append((i, j))
        usados_i.add(i)
        usados_j.add(j)
    return pares


def deslocamento(
    c_t: tuple[float, float], c_t1: tuple[float, float]
) -> tuple[float, float]:
    """Deslocamento aparente ``Δc_t = c_{t+1} − c_t`` em pixels (Req 6.2, 6.4)."""
    return (c_t1[0] - c_t[0], c_t1[1] - c_t[1])


def serie_temporal(
    sequencia: str,
    deteccoes_por_quadro: dict[int, tuple[float, float] | None],
    tempos: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Monta a série temporal por quadro (Req 6.3, 6.4, 7.2, 7.3).

    ``deteccoes_por_quadro`` mapeia número do quadro -> centroide ``(u, v)`` ou ``None``
    (quadro sem detecção). ``Δc`` é definido entre duas **observações consecutivas na
    série** quando ambas têm detecção, mesmo que os quadros estejam amostrados com passo
    fixo (p.ex. 0, 15, 30...). A lacuna que ``Δc`` nunca atravessa é um quadro **sem
    detecção**: se a observação seguinte na série não tem centroide, ``Δc`` não é
    calculado ali (Req 6.3). Quadros sem detecção aparecem marcados
    (``tem_deteccao=False``) e sem centroide nem ``Δc``.
    """
    frames = sorted(deteccoes_por_quadro)
    linhas = []
    for idx, frame in enumerate(frames):
        c = deteccoes_por_quadro[frame]
        tem = c is not None
        linha = {
            "sequencia": sequencia,
            "frame": int(frame),
            "tempo_relativo_s": (tempos or {}).get(frame, np.nan),
            "tem_deteccao": bool(tem),
            "centroide_u": c[0] if tem else np.nan,
            "centroide_v": c[1] if tem else np.nan,
            "delta_u": np.nan,
            "delta_v": np.nan,
        }
        # Δc entre esta observação e a próxima entrada da série, quando ambas têm
        # detecção. Se a próxima entrada é um quadro sem detecção (centroide None),
        # há uma lacuna e Δc não é calculado — não atravessamos a lacuna (Req 6.3).
        if tem and idx + 1 < len(frames):
            prox = deteccoes_por_quadro[frames[idx + 1]]
            if prox is not None:
                du, dv = deslocamento(c, prox)
                linha["delta_u"] = du
                linha["delta_v"] = dv
        linhas.append(linha)
    return pd.DataFrame(linhas, columns=COLUNAS_SERIE_TEMPORAL)


def exportar_serie(df: pd.DataFrame, caminho: str | os.PathLike) -> Path:
    """Exporta a série temporal em CSV (Req 7.2)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)
    return caminho


def _caminho_ascii_saida(caminho: Path) -> tuple[str, Path | None]:
    """Caminho de escrita ASCII para o VideoWriter do OpenCV.

    O VideoWriter do OpenCV não grava em caminhos com caracteres não-ASCII no Windows.
    Devolve ``(caminho_escrita, destino_final)``: se o destino tiver não-ASCII, escreve
    num temporário ASCII e sinaliza o destino final para mover depois; caso contrário
    escreve direto e ``destino_final`` é ``None``.
    """
    if str(caminho).isascii():
        return str(caminho), None
    import tempfile

    tmp = Path(tempfile.gettempdir()) / f"video_{abs(hash(str(caminho)))}{caminho.suffix}"
    return str(tmp), caminho


def exportar_video(
    quadros: list[np.ndarray],
    mascaras: list[Mask | None],
    centroides: list[tuple[float, float] | None],
    caminho: str | os.PathLike,
    fps: float = 30.0,
) -> Path:
    """Gera um vídeo com máscara e centroide sobrepostos (Req 7.1).

    ``quadros``, ``mascaras`` e ``centroides`` têm o mesmo comprimento; entradas
    ``None`` indicam quadro sem detecção (o quadro é escrito sem overlay). Todos os
    quadros são escritos, inclusive os sem detecção, preservando a contagem.
    """
    import cv2
    import shutil

    if not (len(quadros) == len(mascaras) == len(centroides)):
        raise ValueError("quadros, mascaras e centroides devem ter o mesmo tamanho.")
    if not quadros:
        raise ValueError("Nenhum quadro para escrever.")

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    escrita, destino_final = _caminho_ascii_saida(caminho)

    h, w = quadros[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(escrita, fourcc, fps, (w, h))
    try:
        for frame, mask, centro in zip(quadros, mascaras, centroides):
            vis = frame.copy()
            if vis.ndim == 2:
                vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
            if mask is not None:
                m = np.asarray(mask).astype(bool)
                overlay = vis.copy()
                overlay[m] = (0, 255, 255)  # amarelo sobre a pluma
                vis = cv2.addWeighted(overlay, 0.4, vis, 0.6, 0)
            if centro is not None:
                cu, cv_ = int(round(centro[0])), int(round(centro[1]))
                cv2.circle(vis, (cu, cv_), 4, (0, 0, 255), -1)
            writer.write(vis)
    finally:
        writer.release()

    if destino_final is not None:
        shutil.move(escrita, destino_final)
        return destino_final
    return caminho
