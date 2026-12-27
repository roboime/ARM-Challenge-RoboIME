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

Status: o lado do Python foi executado, e a comparação foi testada no GNU Octave com um detector falso. Falta rodar no MATLAB.
