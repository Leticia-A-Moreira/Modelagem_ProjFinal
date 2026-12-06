# Pasta `dados`

Esta pasta contém os dados de entrada do projeto (vídeos), os metadados do vídeo
oficial, o inventário de quadros extraídos e o conjunto de dados anotado para o YOLO.

## Vídeos (`videos/`)

- **Video OFC.mp4** — vídeo oficial (conjunto de **teste**). Fonte: G1 Santos,
  reportagem sobre fumaça na Refinaria Presidente Bernardes (RPBC), Cubatão/SP.
  Metadados completos em `metadados.json`.

- **videoTREINO1 a 4** — vídeos de **treino/validação**, obtidos de plataformas
  públicas da internet (YouTube e Pinterest). Fonte individual não registrada.

- **videoSEMpluma.mp4** — vídeo de estrutura industrial **sem** emissão de pluma,
  usado como fonte de exemplos negativos em um experimento de treino. Obtido de
  plataforma pública da internet.

## Metadados (`metadados.json`)

Ficha de documentação do vídeo oficial, conforme exigido pelo roteiro (seções 3.1 e
3.2). Contém: fonte, local, data/hora em UTC, coordenadas geográficas (latitude e
longitude), incerteza de localização, resolução, FPS e condições de captura. É o
arquivo usado pela etapa de integração meteorológica (ERA5) para associar o vídeo às
condições de vento.

## Inventário de quadros (`inventario_quadros.csv`)

Lista todos os quadros (frames) extraídos dos vídeos. Para cada quadro registra: a
sequência de origem, o papel no dataset (treino/validação/teste), o vídeo de origem,
o número do quadro, o tempo relativo em segundos e o caminho da imagem. Documenta a
etapa de extração e a divisão dos dados por sequência.

## Conjunto de dados anotado (`pluma.v1i.yolov8.zip`)

Dataset exportado do Roboflow no formato YOLOv8, contendo as 85 imagens com suas
anotações (caixas delimitadoras da pluma, arquivos `.txt`) e o `data.yaml`. É o
conjunto usado para treinar o detector YOLO. A divisão final em treino/validação/teste
por sequência é refeita em código (ver notebook), de modo que o vídeo oficial fique
exclusivamente no conjunto de teste.
