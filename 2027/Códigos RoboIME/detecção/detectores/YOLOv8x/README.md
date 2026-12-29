# YOLOv8x

Detector treinado em 06/05/2026 com 55 imagens do simulador (inclui validação).

| Arquivo | Tamanho | Uso |
|---|---|---|
| `best.pt` | 137 MB | Python, com o pacote `ultralytics` |
| `best.onnx` | 273 MB | MATLAB, com `importNetworkFromONNX` |

**Status:** os dois arquivos ainda não estão nesta pasta. Eles passam do limite de 100 MB por arquivo do GitHub e ficam no Drive da equipe.

Classes, nesta ordem: `blue_cube`, `bottle`, `can`, `green_cube`, `marker`, `purple_cube`, `red_cube`, `spam`.

A entrada da rede é 640x640. Mantenha a proporção da foto e complete com borda cinza: esticar a imagem de 1280x720 fez o detector achar menos objetos no teste de 28/12/2026 (64,1% contra 72,5%, com score mínimo de 0,6).
