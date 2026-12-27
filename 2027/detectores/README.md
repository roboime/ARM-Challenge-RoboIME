# Detectores

Todos os detectores de objetos que a equipe já usou no ARM Challenge, reunidos para comparação. São **cópias**: os originais continuam em `2025/` e `2026/`, porque os projetos de lá dependem deles.

O método proposto para comparar os detectores está em [AVALIACAO.md](AVALIACAO.md).

## Pastas

| Pasta | O que detecta | Entrada | Origem |
|---|---|---|---|
| `1_yolox_cor_2025` | YOLOX *small*, só `Bottle` e `Can` | imagem RGB do Gazebo | `2026/Códigos RoboIME`, `2025/Detecção com Yolo` |
| `2_yolox_profundidade_2025` | detector `shapeDetector` | profundidade normalizada, repetida em 3 canais | `2025/Detecção com Yolo` |
| `3_camera_real_2025` | latas, garrafas, marcadores, spam e cubos (classes em `LabelsARM.mat`) e posição 3D | RGB e profundidade da RealSense, 640×480 | `2025/Código real`, `2025/Detecção com Yolo` |
| `4_pointpillars_2025` | só `Can`; inclui também a tentativa sem rede neural, por ICP | nuvem de pontos | `2025/detector por Nuvens de Pontos` |
| `5_simulador_2026` | YOLOv8 com 8 classes, tipo, posição, estado e ângulo | RGB e profundidade do Simulink, 1280×720 | `2026/RoboCup_ARM`, `2026/Códigos RoboIME` |

As 8 classes do YOLOv8 são, em ordem: `blue_cube`, `bottle`, `can`, `green_cube`, `marker`, `purple_cube`, `red_cube`, `spam`.

## Pesos treinados

Só o `Color_Detector.mat` está no repositório. Os demais estão no Drive da equipe. Baixe cada um para a pasta indicada; o `.gitignore` evita que os grandes sejam enviados por engano.

| Arquivo | Tamanho | Data | Pasta de destino |
|---|---|---|---|
| `Color_Detector.mat` | 34 MB | 30/04/2025 | já está em `1_yolox_cor_2025` |
| `Depth_Detector.mat` | 95 MB | 30/04/2025 | `2_yolox_profundidade_2025` |
| `DetectorARMChallenge.mat` | 203 MB | 19/07/2025 | `3_camera_real_2025` |
| `DetectorARMChallenge2.mat` | 203 MB | 20/07/2025 | `3_camera_real_2025` |
| `Detector_teste.mat` (PointPillars) | 85 kB | 01/07/2025 | `4_pointpillars_2025` |
| `Detectores.mat` (PointPillars) | 81 kB | 05/07/2025 | `4_pointpillars_2025` |
| `meuDetectorTreinado.mat` | 239 MB | 04/05/2026 | `5_simulador_2026` |
| YOLOv8m `treino_v1` (`best.pt`, `best.onnx`) | 52 / 104 MB | 06/05/2026 | `5_simulador_2026/yolov8m_0605` |
| YOLOv8x `treino_pesado_v1` | 137 / 273 MB | 06/05/2026 | `5_simulador_2026/yolov8x_0605` |
| YOLOv8s `treino_pesado_v1` | 23 / 45 MB | 08/05/2026, 05h27 UTC | `5_simulador_2026/yolov8s_0805a` |
| YOLOv8s `treino_pesado_v1` | 23 / 45 MB | 08/05/2026, 15h19 UTC | `5_simulador_2026/yolov8s_0805b` |

O `detector_pt.m` de 2026 usa o `meuDetectorTreinado.mat`.

## Cuidados

- **Não use `addpath(genpath(...))` nesta pasta.** Há dois `detector_pt.m` com assinaturas diferentes (pastas 1 e 5), e o MATLAB usaria o primeiro que encontrasse. Adicione uma pasta por vez.
- Os códigos foram copiados sem alteração e ainda têm caminhos absolutos dos computadores antigos (`C:\Users\...`).
- Os códigos das pastas 1, 2 e 4 leem a câmera por ROS. Para usá-los no Simulink é preciso trocar só a leitura da imagem.

## O que ficou de fora

- `2025/Detecção com Yolo/treinamento`: as classes do dataset (`cam10PratoC`, `recordings1`...) são de outro projeto.
- `ARM_2025_Calibration.mat`, coletores de dados, backups `.asv` e notebooks de estudo.
- Os detectores do repositório `visao-computacional`, que são de outras competições.
- Os blocos de detecção dentro do `RoboCup_ARM.slx`, que só chamam os detectores acima.
