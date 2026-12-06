# Pacote `p2` — Pessoa 2 (SR, SAM 2 e Análise Temporal)

Implementa os Capítulos 5, 7 e 8 do projeto: super-resolução, segmentação assistida
por SAM 2 e análise temporal do deslocamento aparente da pluma. A lógica mensurável é
pura e testada; os modelos pesados (YOLO, SAM 2, EDSR) ficam atrás de interfaces finas.

## Módulos

| Módulo | Papel |
|--------|-------|
| `tipos` | `Box`, `Mask`, `Atributos` e colunas canônicas dos CSVs |
| `preprocess` | logging em `transformacoes.csv`, controle bicúbico, `preparar_quadro` |
| `sr` | `EDSRModel` (EDSR 2× via OpenCV `dnn_superres`), download dos pesos |
| `detect` | `filtrar_teste` (puro) e `YoloDetector` (adaptador do `best.pt`) |
| `segment` | `segmentar_quadro` (puro) e `SAM2Segmenter` (via `transformers`) |
| `characterize` | `medir_mascara`, `caracterizar_sequencia`, `exportar_atributos` |
| `temporal` | `associar`, `deslocamento`, `serie_temporal`, `exportar_video` |
| `compare` | `comparar_sr` (com vs. sem SR em três condições) |
| `repro` | `nome_artefato`, `registrar_execucao` |
| `pipeline` | orquestração completa sobre um vídeo |

## Ambiente

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# ultralytics reinstala opencv-python 5.x; o dnn_superres exige a linha 4.x:
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
.\.venv\Scripts\python.exe -m pip install opencv-contrib-python==4.10.0.84
# torch/torchvision CPU:
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Testes

```powershell
.\.venv\Scripts\python.exe -m pytest        # 33 testes (property + integração + smoke)
```

## Execução

- Notebook: `notebooks/sr_sam2_temporal_pluma.ipynb` (encadeia o pipeline completo).
- Ensaios de linha de comando: `scripts/checkpoint_a.py` e `scripts/checkpoint_b.py`.

## Observações de dados

`dados/videos/Video OFC.mp4` e `resultados/pesos/best.pt` chegam via Git LFS. Enquanto
estiverem como stubs (2 bytes), o notebook e o `checkpoint_b` caem para um vídeo de
treino e um detector de caixa central, apenas para validar o fluxo. Com os arquivos
reais presentes, o notebook usa o vídeo oficial e o `best.pt` automaticamente.
