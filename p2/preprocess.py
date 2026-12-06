"""Pré-processamento e logging de transformações (Cap. 5).

Registra cada transformação aplicada a um quadro em ``transformacoes.csv``, preserva
sempre a cópia original e mantém vinculados os caminhos de origem e de saída. A
ampliação por super-resolução vive em :mod:`p2.sr`; aqui fica a orquestração e o
controle bicúbico.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from p2.tipos import COLUNAS_TRANSFORMACOES


class PesosSRIndisponiveis(RuntimeError):
    """Pesos do modelo de super-resolução não encontrados localmente."""


class FalhaEscritaImagem(RuntimeError):
    """Não foi possível gravar a imagem no caminho indicado."""


def escrever_imagem(caminho: str | os.PathLike, img: np.ndarray) -> Path:
    """Grava uma imagem de forma robusta a caminhos não-ASCII (Windows).

    ``cv2.imwrite`` falha silenciosamente (retorna ``False``, sem exceção) quando o
    caminho contém caracteres não-ASCII, como acentos. Esta função codifica a imagem em
    memória e grava os bytes com o I/O do Python, que aceita qualquer caminho, e
    levanta ``FalhaEscritaImagem`` se algo der errado — nada de falha silenciosa.
    """
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    sufixo = caminho.suffix or ".png"
    ok, buffer = cv2.imencode(sufixo, img)
    if not ok:
        raise FalhaEscritaImagem(f"Nao consegui codificar a imagem para {caminho}")
    caminho.write_bytes(buffer.tobytes())
    return caminho


def registrar_transformacao(
    log_path: str | os.PathLike,
    id_quadro: str,
    tipo: str,
    parametros: dict | None,
    arquivo_origem: str | os.PathLike,
    arquivo_saida: str | os.PathLike,
) -> None:
    """Acrescenta uma linha ao ``transformacoes.csv`` (Req 1.1, 1.3).

    Cria o arquivo com cabeçalho na primeira escrita. ``parametros`` é serializado
    como JSON compacto para caber em uma célula.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    escrever_cabecalho = not log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if escrever_cabecalho:
            writer.writerow(COLUNAS_TRANSFORMACOES)
        writer.writerow(
            [
                id_quadro,
                tipo,
                json.dumps(parametros or {}, ensure_ascii=False, sort_keys=True),
                str(arquivo_origem),
                str(arquivo_saida),
            ]
        )


def ampliar_bicubico(img: np.ndarray, fator: int = 2) -> np.ndarray:
    """Amplia uma imagem por interpolação bicúbica (controle, Req 2.2)."""
    altura, largura = img.shape[:2]
    return cv2.resize(
        img,
        (largura * fator, altura * fator),
        interpolation=cv2.INTER_CUBIC,
    )


def preparar_quadro(
    img: np.ndarray,
    id_quadro: str,
    log_path: str | os.PathLike,
    metodo: str,
    dir_saida: str | os.PathLike,
    sr_model=None,
    fator: int = 2,
) -> tuple[np.ndarray, Path]:
    """Aplica uma transformação a um quadro, preservando o original (Req 1.2, 1.3).

    ``metodo`` é um de ``"original"``, ``"bicubico"`` ou ``"sr"``. Salva o resultado em
    ``dir_saida`` com nome derivado de ``id_quadro`` e ``metodo``, registra a
    transformação e devolve ``(imagem_saida, caminho_saida)``. Nunca sobrescreve a
    imagem de entrada, que é salva separadamente como ``..._original.png`` para manter o
    vínculo origem↔saída.
    """
    dir_saida = Path(dir_saida)
    dir_saida.mkdir(parents=True, exist_ok=True)

    caminho_origem = dir_saida / f"{id_quadro}_original.png"
    if not caminho_origem.exists():
        escrever_imagem(caminho_origem, img)

    if metodo == "original":
        saida = img.copy()
        parametros = {"fator": 1}
    elif metodo == "bicubico":
        saida = ampliar_bicubico(img, fator)
        parametros = {"fator": fator, "interpolacao": "bicubica"}
    elif metodo == "sr":
        if sr_model is None:
            raise PesosSRIndisponiveis(
                "Modelo de super-resolucao nao fornecido para o metodo 'sr'."
            )
        saida = sr_model.upscale(img)
        parametros = {"fator": fator, "modelo": getattr(sr_model, "nome", "sr")}
    else:
        raise ValueError(f"Metodo desconhecido: {metodo!r}")

    caminho_saida = dir_saida / f"{id_quadro}_{metodo}.png"
    escrever_imagem(caminho_saida, saida)

    registrar_transformacao(
        log_path=log_path,
        id_quadro=id_quadro,
        tipo=metodo,
        parametros=parametros,
        arquivo_origem=caminho_origem,
        arquivo_saida=caminho_saida,
    )
    return saida, caminho_saida
