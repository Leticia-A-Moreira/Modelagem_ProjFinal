"""Reprodutibilidade dos artefatos (Cap. 5/10).

Nomeia os artefatos de forma distinta por (sequência, condição) e registra a versão dos
modelos e os parâmetros de cada execução, de modo que as etapas possam ser repetidas
com os mesmos resultados.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def _slug(texto: str) -> str:
    """Normaliza um rótulo para uso seguro em nome de arquivo."""
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(texto)).strip("_")


def nome_artefato(
    base: str | os.PathLike,
    sequencia: str,
    condicao: str,
    tipo: str,
    extensao: str,
) -> Path:
    """Caminho de artefato distinto por (sequência, condição) (Req 8.2).

    O nome inclui sequência, condição e tipo, garantindo que pares distintos de
    (sequência, condição) nunca colidam. ``extensao`` com ou sem ponto.
    """
    base = Path(base)
    ext = extensao if extensao.startswith(".") else f".{extensao}"
    nome = f"{_slug(sequencia)}__{_slug(condicao)}__{_slug(tipo)}{ext}"
    return base / nome


def registrar_execucao(
    config: dict,
    caminho: str | os.PathLike,
    versoes_modelos: dict | None = None,
) -> Path:
    """Grava um registro de execução em JSON (Req 8.1, 8.3).

    Inclui o horário UTC, as versões dos modelos (SR, SAM 2) e os parâmetros de
    configuração. O conteúdo é determinístico dado ``config`` e ``versoes_modelos``,
    exceto o carimbo de tempo.
    """
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    registro = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
        "versoes_modelos": versoes_modelos or {},
        "config": config,
    }
    caminho.write_text(
        json.dumps(registro, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return caminho
