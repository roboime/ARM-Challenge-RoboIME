# O YOLO perde qualidade no MATLAB?

O `comparar_pt_mat.m` passa as mesmas imagens pelo `best.pt`, no Python, e pelo detector do MATLAB, e mostra o que mudou.

## Preparar

1. No MATLAB: Computer Vision Toolbox, Deep Learning Toolbox e *Deep Learning Toolbox Converter for ONNX Model Format*.
2. Baixe o repositório [Pretrained-YOLOv8-Network-For-Object-Detection](https://github.com/matlab-deep-learning/Pretrained-YOLOv8-Network-For-Object-Detection).
3. No Python: `pip install ultralytics`.
4. Coloque o `best.pt` e o `best.onnx` **do mesmo treino** em uma pasta.
5. Separe as imagens: uma pasta comum ou uma exportação YOLOv8 do Roboflow, com `images/` e `labels/`. Com `labels/`, o script também mede os acertos.

## Rodar

```matlab
addpath('C:\caminho\Pretrained-YOLOv8-Network-For-Object-Detection')
addpath('C:\caminho\ARM-Challenge-RoboIME\2027\detectores\comparacao')

r = comparar_pt_mat('C:\pesos\best.pt', 'C:\pesos\best.onnx', 'C:\imagens');
```

O script importa o `.onnx`, salva `best_matlab.mat` na mesma pasta e testa esse `.mat`. Para testar um `.mat` pronto, passe-o no lugar do `.onnx`. Se o MATLAB não achar o Python, passe o caminho: `comparar_pt_mat(pt, onnx, imagens, 0.6, 'C:\...\python.exe')`.

## Testar vários modelos e os dois caminhos

```matlab
resumo = testar_todos('C:\pesos', 'C:\imagens');
```

`C:\pesos` tem uma subpasta por modelo, com o `.pt` e o `.onnx`. Cada `.onnx` precisa de um nome diferente. O teste roda primeiro o importador da MathWorks e depois o caminho do `conversor_onnx_mat.m`, que estica a imagem. Como o conversor salva só a rede, o `DetectorRedeCrua.m` transforma a saída dela em caixas.

## Ler o resultado

| Linha | Sem perda | Se der diferente |
|---|---|---|
| Só o .pt viu / Só o MATLAB viu | perto de 0 | os scores mudaram o bastante para cruzar o limiar |
| Mesma caixa, classe diferente | 0 | a ordem das classes pode estar errada na importação |
| Sobreposição média das caixas | perto de 1 | o MATLAB arredonda para pixel inteiro, então um pouco abaixo de 1 é normal |
| Robô escolheria o mesmo objeto | perto de 100% | a conversão muda a decisão do robô |

O `meuDetectorTreinado.mat` não tem um `.pt` conhecido. Compará-lo com um `best.pt` mede dois modelos diferentes, e não a perda da conversão.

O script serve para YOLOv8. O repositório da MathWorks não foi feito para o YOLO26.

## Resultado no MATLAB R2026b (28/12/2026)

Quatro YOLOv8 de 2026, 56 imagens de 1280x720 com 320 objetos, score mínimo 0,6.

| | v8m 06/05 | v8x 06/05 | v8s 08/05 05h27 | v8s 08/05 15h19 |
|---|---|---|---|---|
| Objetos achados, `.pt` | 69,1% | 73,4% | 36,9% | 37,2% |
| Objetos achados, conversor (imagem esticada) | 50,3% | 64,1% | 31,6% | 28,1% |
| Objetos achados, mesma rede sem esticar | 68,8% | 72,5% | 36,6% | 37,5% |
| Mesmo alvo do robô, conversor | 48,2% | 58,9% | 42,9% | 39,3% |
| Mesmo alvo do robô, sem esticar | 87,5% | 92,9% | 96,4% | 94,6% |

- A perda vem de esticar a imagem. Com a mesma entrada, a rede no MATLAB e o ONNX no Python deram o mesmo resultado (diferença de score até 0,00001, em 3 imagens por modelo).
- O teste sem esticar foi feito à parte e ainda não está nesta pasta.
- O `importYOLOv8Model` da MathWorks falha nos quatro modelos: `Layer "images_BatchSizeVerifier" does not exist`.
- O `.mat` do conversor precisa da pasta `+nome` criada na importação, no path. Sem ela, o `predict` dá erro.
- Não use a tabela para escolher o melhor modelo: quase todas as imagens já foram usadas no treino ou na validação de pelo menos um deles.
