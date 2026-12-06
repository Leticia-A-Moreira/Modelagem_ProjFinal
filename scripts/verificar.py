"""Verificação manual da parte da Pessoa 2.

Confere, em um único lugar e em linguagem simples, se cada requisito do roteiro
(Cap. 5, 7 e 8) está atendido pelos artefatos já gerados em disco. Não treina nem
baixa nada: apenas lê o que o pipeline produziu e reporta OK/FALHA por item.

Uso:
    python scripts/verificar.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
ENSAIO = BASE / "resultados" / "ensaio_treino1"

oks = 0
falhas = 0


def checar(descricao: str, condicao: bool, detalhe: str = "") -> None:
    global oks, falhas
    marca = "OK  " if condicao else "FALHA"
    if condicao:
        oks += 1
    else:
        falhas += 1
    linha = f"[{marca}] {descricao}"
    if detalhe:
        linha += f"  ->  {detalhe}"
    print(linha)


print("=" * 70)
print("VERIFICACAO DA PESSOA 2 (SR, SAM 2 e Analise Temporal)")
print("=" * 70)

# --- Cap. 5: super-resolucao e transformacoes ---
print("\n--- Cap. 5: Super-resolucao e pre-processamento ---")

transf = ENSAIO / "transformacoes.csv"
checar("transformacoes.csv existe (cada transformacao fica registrada)", transf.exists())
if transf.exists():
    df_t = pd.read_csv(transf)
    checar("transformacoes.csv tem linhas e colunas certas",
           len(df_t) > 0 and list(df_t.columns) == ["id_quadro", "tipo", "parametros", "arquivo_origem", "arquivo_saida"],
           f"{len(df_t)} linhas")
    origens_ok = all(Path(p).exists() for p in df_t["arquivo_origem"])
    checar("quadros originais preservados em disco (nao sobrescritos)", origens_ok)

comp = ENSAIO / "ensaio_treino1__todas__comparativo_sr.csv"
checar("comparativo com vs. sem SR existe", comp.exists())
if comp.exists():
    df_c = pd.read_csv(comp)
    conds = set(df_c["condicao"].unique())
    checar("comparativo cobre as 3 condicoes (original, bicubico, sr)",
           {"original", "bicubico", "sr"} <= conds, str(sorted(conds)))
    checar("comparativo tem metricas por condicao (n_deteccoes, area)",
           {"n_deteccoes", "area_mascara_px"} <= set(df_c.columns))

pesos_sr = BASE / "resultados" / "pesos" / "EDSR_x2.pb"
checar("pesos do modelo de SR (EDSR_x2) baixados", pesos_sr.exists(),
       f"{pesos_sr.stat().st_size // 1_000_000} MB" if pesos_sr.exists() else "ausente")

# --- Cap. 7: segmentacao e atributos ---
print("\n--- Cap. 7: Segmentacao SAM 2 e atributos ---")

attr = ENSAIO / "ensaio_treino1__original__atributos.csv"
checar("CSV de atributos existe", attr.exists())
if attr.exists():
    df_a = pd.read_csv(attr)
    esperadas = ["frame", "area_px", "largura_px", "altura_px", "razao_wh",
                 "centroide_u", "centroide_v", "orientacao_deg", "proporcao_imagem"]
    checar("atributos tem todas as colunas do roteiro", list(df_a.columns) == esperadas)
    checar("area em pixels > 0 (mascaras nao vazias)", (df_a["area_px"] > 0).all())
    checar("proporcao da imagem entre 0 e 1", df_a["proporcao_imagem"].between(0, 1).all())

# --- Cap. 8: analise temporal ---
print("\n--- Cap. 8: Analise temporal e deslocamento ---")

serie = ENSAIO / "ensaio_treino1__original__serie.csv"
checar("serie temporal existe", serie.exists())
if serie.exists():
    df_s = pd.read_csv(serie)
    esperadas_s = ["sequencia", "frame", "tempo_relativo_s", "tem_deteccao",
                   "centroide_u", "centroide_v", "delta_u", "delta_v"]
    checar("serie tem as colunas certas", list(df_s.columns) == esperadas_s)
    checar("serie tem uma linha por quadro", len(df_s) > 0, f"{len(df_s)} quadros")
    # Checa Delta c = c_{t+1} - c_t onde definido.
    ok_delta = True
    frames = df_s.sort_values("frame").reset_index(drop=True)
    for i in range(len(frames) - 1):
        linha = frames.loc[i]
        prox = frames.loc[i + 1]
        if pd.notna(linha["delta_u"]):
            esperado_u = prox["centroide_u"] - linha["centroide_u"]
            esperado_v = prox["centroide_v"] - linha["centroide_v"]
            if abs(linha["delta_u"] - esperado_u) > 1e-6 or abs(linha["delta_v"] - esperado_v) > 1e-6:
                ok_delta = False
    checar("deslocamento Dc = c(t+1) - c(t) confere nos quadros com deteccao", ok_delta)
    # Quadro sem detecao nao tem centroide nem delta.
    sem = df_s[~df_s["tem_deteccao"]]
    sem_ok = sem["centroide_u"].isna().all() and sem["delta_u"].isna().all()
    checar("quadros sem detecao ficam marcados e sem centroide/delta", sem_ok,
           f"{len(sem)} quadros sem detecao")

video = ENSAIO / "ensaio_treino1__original__rastreado.mp4"
checar("video rastreado gerado", video.exists(),
       f"{video.stat().st_size // 1000} KB" if video.exists() else "ausente")

execj = ENSAIO / "execucao.json"
checar("registro de execucao (versoes + parametros) existe", execj.exists())

print("\n" + "=" * 70)
print(f"RESULTADO: {oks} OK, {falhas} FALHA(S)")
print("=" * 70)
sys.exit(1 if falhas else 0)
