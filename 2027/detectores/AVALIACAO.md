# Avaliar se o detector acerta o tipo

A pergunta é uma só: **quando há um objeto na imagem, o detector diz o tipo certo?** Posição, ângulo e tempo não entram.

## O que é medido

Para cada objeto anotado há três resultados possíveis: tipo certo, tipo trocado ou objeto não visto.

| Número | O que significa |
|---|---|
| **Acerto geral de tipo** | objetos com o tipo certo ÷ todos os objetos. É a nota para comparar os detectores. |
| **Acerto por tipo** | a mesma conta para lata, garrafa, spam, marcador e os dois grupos de cubos. Mostra onde ele erra. |
| **Acerto do alvo** | imagens em que a detecção de maior score está sobre um objeto e com o tipo certo. O robô só usa essa detecção. |
| Alarmes falsos | detecções onde não há objeto anotado. |

Os tipos são os 6 do `detector_pt.m`. Trocar cubo verde por roxo, ou azul por vermelho, não conta como erro, porque o robô os trata igual.

A caixa só serve para saber de qual objeto a detecção está falando (sobreposição de pelo menos 50%). O score mínimo é 0,6, o mesmo do robô.

## As imagens: o teste atual não serve

O dataset da competição é o `robocup2026`, no Roboflow: 605 imagens de 1280×720 com as 8 classes, divididas em 435 de treino, 114 de validação e 56 de teste. A imagem que abrimos é do simulador.

O problema são as 56 de teste. Comparando os nomes com o dataset usado no YOLOv8s de 08/05 (15h19 UTC), **55 das 56 já estavam lá**: 48 no treino e 7 na validação. Avaliar com elas mediria memória, e favoreceria justamente esse detector.

Para uma comparação justa, grave imagens novas:

1. No simulador, mude os objetos de lugar e de rotação. Repetir os mundos antigos traz de volta cenas quase iguais às do treino.
2. Grave cerca de 100 imagens com o `salvarImagemScript.m`, de `2026/Códigos RoboIME`, passando pelas 7 poses de busca. Garanta pelo menos 30 objetos de cada tipo.
3. Anote no Roboflow com as mesmas 8 classes, em um projeto separado, para que nunca entrem em treino.
4. Exporte no formato YOLOv8, sem aumento e sem redimensionar.

Com 30 objetos de um tipo, a margem de erro ainda é grande: 90% de acerto pode ser algo entre 74% e 97%. Diferenças pequenas entre detectores não significam nada nesse tamanho.

## Como rodar

> No R2026b, a importação dos `.onnx` falha (veja o README). Por enquanto, este código só pode funcionar com detectores em `.mat`.

```matlab
addpath('avaliacao')
addpath('C:\caminho\Pretrained-YOLOv8-Network-For-Object-Detection')   % para os YOLOv8

teste  = 'dataset/teste_novo';                        % com images/ e labels/
treino = {'dataset/maio/train', 'dataset/maio/valid'};

arquivos = {'pesos/meuDetectorTreinado.mat', ...
            'pesos/yolov8m_0605/best.onnx', ...
            'pesos/yolov8x_0605/best.onnx', ...
            'pesos/yolov8s_0805a/best.onnx', ...
            'pesos/yolov8s_0805b/best.onnx'};

for k = 1:numel(arquivos)
    fprintf('\n===== %s =====\n', arquivos{k});
    detector = carregar_detector(arquivos{k});
    r(k) = avaliar_tipo(detector, teste, treino);
end
```

A função pula sozinha as imagens cujo nome aparece nas pastas de treino e avisa quantas pulou. Ela não percebe cenas parecidas com nomes diferentes.

`r(k).matriz` guarda as trocas. A linha é o tipo real e a coluna é o tipo previsto, de 1 a 6. A coluna 7 são os objetos não vistos e a linha 7, os alarmes falsos.

## Como escolher

1. Fique com o maior acerto geral de tipo.
2. Se a diferença for pequena, desempate pelo acerto do alvo.
3. Olhe o acerto por tipo antes de decidir. Um detector pode ter boa nota geral e quase nunca reconhecer o marcador.
