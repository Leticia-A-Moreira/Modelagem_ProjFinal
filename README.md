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
│   ├── videos/                  # vídeos: oficial, treino/validação e negativo
│   ├── metadados.json           # ficha do vídeo oficial (fonte, lat/lon, UTC)
│   ├── inventario_quadros.csv   # lista dos frames extraídos
│   └── pluma.v1i.yolov8.zip     # dataset anotado (YOLOv8)
├── notebooks/
│   └── deteccao_yolo_pluma.ipynb     # Pessoa 1: extração, dataset e treino YOLO
├── resultados/
│   ├── pesos/                   # modelos treinados (best.pt)
│   └── figuras/                 # figuras de detecção para o relatório
└── requirements.txt             # dependências do projeto
```
