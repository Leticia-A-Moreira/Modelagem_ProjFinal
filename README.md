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
├── dados/
│   ├── videos/                       # vídeos: oficial, treino/validação e negativo
│   ├── ERA5/                         # dados de vento do ERA5 (.nc)
│   ├── metadados.json                # ficha do vídeo oficial (fonte, lat/lon, UTC)
│   ├── inventario_quadros.csv        # lista dos frames extraídos
│   └── pluma.v1i.yolov8.zip          # dataset anotado (YOLOv8)
├── notebooks/
│   ├── deteccao_yolo_pluma.ipynb         # Pessoa 1: dados e treino YOLO
│   ├── sr_sam2_temporal_pluma.ipynb      # Pessoa 2: super-resolução, SAM 2, temporal
│   ├── analise_era5.ipynb                # Pessoa 3: análise ERA5
│   └── Integracao_ERA5_Pluma_v2.ipynb    # Pessoa 3: integração ERA5 + visual
├── p2/                               # Pessoa 2: módulos (preproc, SR, SAM, temporal)
├── scripts/                          # scripts de verificação/checkpoints
├── tests/                            # testes automatizados
├── relatorio/
│   └── relatorio.pdf            # relatório explicando o projeto
├── resultados/
│   ├── pesos/                        # modelos YOLO treinados (best.pt)
│   ├── figuras/                      # figuras de detecção (YOLO)
│   ├── ERA5/                         # saídas meteorológicas (figuras e CSVs)
│   └── integracao/                   # integração visual + temporal (frames, CSVs)
├── requirements.txt               # dependências do projeto
└── pytest.ini                     # configuração dos testes

```

---

## Apresentação em vídeo

Apresentação do projeto final da disciplina de Modelagem Computacional — ICT/UNIFESP, abordando a metodologia, os resultados e as conclusões do trabalho.

[![Apresentação do projeto](https://img.youtube.com/vi/X-Qhn8vSp88/hqdefault.jpg)](https://youtu.be/X-Qhn8vSp88)

*Clique na imagem para assistir à apresentação completa.*
