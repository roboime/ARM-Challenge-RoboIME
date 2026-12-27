# Proposta: como avaliar os detectores no ambiente de 2026

Status: proposta. Nada aqui foi executado no MATLAB ainda.

## Ideia

Gerar no `2026/RoboCup_ARM` um conjunto fixo de cenas com gabarito automático e passar **as mesmas cenas** por todos os detectores. A simulação roda uma vez para gravar os dados; a comparação roda depois, sem Simulink.

A nota principal é a **taxa de acerto útil**: a fração dos objetos visíveis em que o detector acerta o tipo **e** a posição horizontal com erro de até 1 cm. É o que decide se a garra pega o objeto. O mAP entra como diagnóstico.

O limite de 1 cm vem da folga da garra: supondo a Robotiq 2F-85, com 85 mm de abertura, e uma lata de 66 mm (medida na malha do simulador), sobram cerca de 9,5 mm de cada lado. Confirme o modelo da garra antes de fixar o valor.

## 1. Gravar as cenas

O modelo já fornece o necessário: câmera de 1280×720 com `fx = fy = 1109`, `cx = 640`, `cy = 360`, saída de profundidade e pose da câmera. Cada mundo tem 33 objetos: 10 latas, 9 garrafas, 8 cubos, 3 marcadores e 3 spams.

| Conjunto | Cenas | Para quê |
|---|---|---|
| A. Oficial | `example_world` e `example_world2`, vistos das 7 poses de `pos_busca` (14 imagens) | condição real da prova |
| B. Aleatório | cerca de 200 imagens com posição e rotação dos objetos sorteadas, semente fixa | medir generalização |

O conjunto B é o que decide. Os YOLOv8 podem ter sido treinados com imagens dos mundos oficiais, o que inflaria a nota no conjunto A. Nenhuma imagem de B pode entrar em treino.

Espere os objetos assentarem antes de gravar, porque eles têm física ligada. Para cada imagem, salve `rgb`, `depth`, a pose da câmera e o gabarito.

## 2. Gabarito automático

1. Dê um `ActorClassId` diferente (1 a 33) a cada objeto. Hoje os objetos conferidos têm 0.
2. Ative **Output semantic segmentation** no bloco *Simulation 3D Camera*.
3. Cada valor na imagem de rótulos vira a máscara de um objeto, e os limites da máscara são a caixa correta.
4. Leia a posição e a rotação de cada ator depois de assentar e converta para a base do robô, que está em `[-0.5 0 1.35]` no mundo.

Ignore, sem contar como erro, objetos com menos de 30% da área visível ou cortados pela borda.

**Teste isto primeiro, com uma imagem.** A documentação diz que `ActorClassId` aplica o rótulo pelo MATLAB, mas não traz exemplo. Se não funcionar, projete os vértices da malha de cada ator na câmera e use a profundidade para descartar o que está escondido.

## 3. Colocar todos na mesma interface

Cada detector ganha um adaptador com a mesma saída:

```matlab
[caixas, scores, classes] = adaptador(rgb, depth)   % caixas em [x y w h], pixels de 1280x720
```

O adaptador prepara a entrada que o detector espera (redimensionar para 640×480, normalizar a profundidade, montar a nuvem), traz a caixa de volta para 1280×720 e traduz os nomes das classes. Três casos pedem atenção:

- **`Color_Detector`** só conhece lata e garrafa. Compare todos nessas duas classes e, em outra tabela, nas 8. Na segunda, classe que o detector não conhece conta como não detectada.
- **YOLOv8** precisa ser importado do `.onnx`. Confira em algumas imagens se o resultado no MATLAB bate com o do `best.pt` em Python; senão a avaliação mede o erro de importação.
- **PointPillars** devolve caixa 3D e só conhece lata. Projete a caixa na imagem para o mAP.

O cálculo de posição, estado e ângulo do `detector_pt.m` de 2026 (etapas 3 a 8) deve ser o mesmo para todos os detectores 2D. Assim a diferença entre eles vem só da detecção. Para rodar em lote, tire as figuras e o `pause(2)` e receba o detector como argumento.

## 4. Métricas

| Nível | Métrica | Como medir |
|---|---|---|
| **Principal** | taxa de acerto útil | tipo certo (1 a 6) e erro horizontal ≤ 1 cm |
| Detecção | mAP50 e mAP50-95, por classe | `evaluateObjectDetection` |
| Detecção | precisão, recall e matriz de confusão com score ≥ 0,6 | limiar que o código usa hoje |
| Posição | mediana e percentil 95 do erro horizontal e em Z | contra a pose do ator |
| Orientação | acerto de em pé/deitado e erro de ângulo | cubo se repete a cada 90°; objeto em pé e redondo não conta |
| Tempo | mediana e percentil 95 por imagem | mesmo PC, descartando a primeira chamada |

Trocar cubo verde por roxo, ou azul por vermelho, não prejudica a prova, porque o `detector_pt.m` junta esses pares no mesmo tipo. Por isso a métrica principal usa o tipo, e o mAP usa a classe.

Núcleo da medição de mAP:

```matlab
% resultados: tabela com caixas, scores e classes, uma linha por imagem
% gabarito:   tabela com caixas e classes, na mesma ordem
m = evaluateObjectDetection(resultados, gabarito, 0.5:0.05:0.95);
[resumo, porClasse] = summarize(m);
```

Rode os detectores com limiar baixo (0,01) para calcular o mAP. Com 0,6, a curva fica cortada e a nota sai menor. Aplique o 0,6 só nas métricas de operação.

## 5. Como escolher

1. Elimine quem não reconhece todos os tipos da prova ou é lento demais para o ciclo do robô.
2. Ordene pela taxa de acerto útil no conjunto B.
3. Calcule o intervalo de confiança de 95% por bootstrap, sorteando **cenas** e não objetos. Se a diferença entre dois detectores incluir zero, trate como empate e fique com o mais rápido.
4. Rode os dois melhores no ciclo completo, 10 vezes em cada mundo oficial, e conte quantos objetos chegam à lixeira certa.

## Pontos de partida

Resultados da validação feita durante o treino, lidos dos `results.csv`:

| Modelo | mAP50 | mAP50-95 |
|---|---|---|
| YOLOv8x, 06/05 | 0,965 | 0,867 |
| YOLOv8m, 06/05 | 0,867 | 0,813 |
| YOLOv8s, 08/05, 15h19 UTC | 0,555 | 0,405 |
| YOLOv8s, 08/05, 05h27 UTC | 0,550 | 0,388 |

Não dá para escolher por esta tabela. Os datasets de 06/05 e 08/05 parecem ser versões diferentes, então as notas podem não ser comparáveis.

## Corrigir antes de medir ângulo

No `2026/RoboCup_ARM/detector_pt.m`, para lata, garrafa, spam e marcador, `roll` e `yaw` saem de `atan2d` em **graus**, mas depois passam por `mod(angulo, 2*pi)` e `rad2deg`, que esperam **radianos**. O ângulo enviado ao robô fica errado. Cubos não são afetados. Trocar `atan2d` por `atan2` exige também mudar o limite de 45 usado em `pitch` para `pi/4`. A cópia nesta pasta mantém o erro original.

## Referências

- [evaluateObjectDetection](https://www.mathworks.com/help/vision/ref/evaluateobjectdetection.html) (R2023b ou mais novo; o projeto está em R2025b)
- [objectDetectionMetrics](https://www.mathworks.com/help/vision/ref/objectdetectionmetrics.html)
- [sim3d.Actor](https://www.mathworks.com/help/sl3d/sim3d.actor.html), propriedade `ActorClassId`
- [Rótulos para segmentação semântica](https://www.mathworks.com/help/sl3d/apply-labels-to-unreal-scene-elements-for-semantic-segmentation-and-object-detection.html)
- [Simulation 3D Camera](https://www.mathworks.com/help/sl3d/simulation3dcamera.html)
