# Modelagem Computacional - Projeto Final Pluma

Projeto final da disciplina de Modelagem Computacional (Profa. Raquel Lobosco).

Fluxo computacional para **detectar e caracterizar plumas em vídeos**, combinando
detecção com YOLO, segmentação com SAM 2, super-resolução, análise temporal e
integração com dados meteorológicos do Copernicus ERA5.

## Integrantes

| Pessoa | Nome | Responsabilidade | Seções |
|--------|------|------------------|-----------|
| 1 | Letícia | Dados, Vídeo e YOLO | 3, 4, 6 |
| 2 | Lucas | Super-resolução, SAM 2 e Temporal | 5, 7, 8 |
| 3 | Vinicius | ERA5, Metadados e Relatório | 2, 9, 10 |

## Estrutura do repositório

```
Modelagem_ProjFinal/
├── dados/          # vídeos (ou links), frames, anotações e metadados
├── notebooks/      # um notebook por pessoa
├── resultados/     # CSVs, pesos do modelo, figuras e vídeos de saída
├── relatorio/      # relatório final
├── data.yaml       # configuração do dataset YOLO
└── requirements.txt
```
