# Detectores de 2026

Detectores de objetos usados no simulador do ARM Challenge em 2026, como usá-los no MATLAB e como medir se eles acertam o tipo do objeto.

- `codigo_2026/`: cópias, sem alteração, do código que está em `2026/`.
- `avaliacao/`: funções para abrir um detector e medir o acerto de tipo. O método está em [AVALIACAO.md](AVALIACAO.md).
- `pesos/`: crie esta pasta e baixe para ela os arquivos do Drive da equipe. O git a ignora.

Status: a contagem de acertos foi testada no GNU Octave com um detector falso. As funções de `avaliacao/` ainda não rodaram no MATLAB.

## Os detectores

| Detector | Arquivos | Data | Imagens no dataset de treino |
|---|---|---|---|
| `meuDetectorTreinado`, o que o `detector_pt.m` usa | `.mat`, 239 MB | 04/05/2026 | não sabemos |
| YOLOv8m `treino_v1` | `best.pt` 52 MB, `best.onnx` 104 MB | 06/05/2026 | 16, pela hora do treino (não confirmado) |
| YOLOv8x `treino_pesado_v1` | `best.pt` 137 MB, `best.onnx` 273 MB | 06/05/2026 | 55 |
| YOLOv8s `treino_pesado_v1` | `best.pt` 23 MB, `best.onnx` 45 MB | 08/05/2026, 05h27 UTC | 377 |
| YOLOv8s `treino_pesado_v1` | `best.pt` 23 MB, `best.onnx` 45 MB | 08/05/2026, 15h19 UTC | 594 |

O número de imagens inclui as de validação. Os YOLOv8 conhecem 8 classes, nesta ordem: `blue_cube`, `bottle`, `can`, `green_cube`, `marker`, `purple_cube`, `red_cube`, `spam`.

O Roboflow também tem dois YOLO26s treinados com o mesmo dataset. Eles não estão no Drive.

O `Color_Detector.mat`, que aparece em `2026/Códigos RoboIME`, ficou de fora: é de abril de 2025 e só conhece lata e garrafa.

## Como usar no MATLAB

Todo detector funciona do mesmo jeito: entra uma imagem RGB e saem três listas, com uma linha por objeto encontrado.

```matlab
[caixas, scores, classes] = detect(detector, imagem);
```

- `caixas`: `[x y largura altura]` em pixels, com `x` e `y` no canto superior esquerdo.
- `scores`: confiança de 0 a 1.
- `classes`: nome do objeto, como `can` ou `bottle`.

O que muda é como se obtém o `detector`, que depende do arquivo.

### 1. Arquivo `.mat`: o caminho mais simples

O detector já está salvo como objeto do MATLAB.

```matlab
addpath('avaliacao')
detector = carregar_detector('pesos/meuDetectorTreinado.mat');

imagem = imread('teste.png');
[caixas, scores, classes] = detect(detector, imagem);

bons = scores >= 0.6;              % o mesmo corte do detector_pt.m
caixas = caixas(bons, :);  scores = scores(bons);  classes = classes(bons);

figure
imshow(insertObjectAnnotation(imagem, 'rectangle', caixas, ...
       string(classes) + ": " + string(round(scores, 2))))
```

Precisa da Computer Vision Toolbox, da Deep Learning Toolbox e do pacote que criou o detector. Para saber qual é, rode `class(detector)`. Se for `yoloxObjectDetector`, instale a *Automated Visual Inspection Library* (até a R2026a) ou a *Visual Inspection Toolbox* com o add-on de YOLOX (a partir da R2026b).

### 2. Arquivo `.onnx`: importar o YOLOv8

> **Não funciona no R2026b.** No teste de 28/12/2026, o `importYOLOv8Model` falhou nos quatro YOLOv8 com `Layer "images_BatchSizeVerifier" does not exist`. Enquanto isso não for resolvido, use o `.pt` pelo Python (item 3). A rede importada com `importNetworkFromONNX` rodou e ficou quase igual ao `.pt`, desde que a imagem mantenha a proporção.

A MathWorks mantém um repositório que transforma o ONNX do YOLOv8 em um detector com `detect`.

1. Instale a Computer Vision Toolbox, a Deep Learning Toolbox e o *Deep Learning Toolbox Converter for ONNX Model Format*. O repositório pede R2024a ou mais novo.
2. Baixe o [Pretrained-YOLOv8-Network-For-Object-Detection](https://github.com/matlab-deep-learning/Pretrained-YOLOv8-Network-For-Object-Detection).
3. Importe e salve em `.mat`, para não importar toda vez:

```matlab
addpath('avaliacao')
addpath('C:\caminho\Pretrained-YOLOv8-Network-For-Object-Detection')

detector = carregar_detector('pesos/yolov8x_0605/best.onnx');
save('pesos/yolov8x_0605.mat', 'detector', '-v7.3')
```

O repositório precisa continuar no path também quando você abrir esse `.mat`.

Neste detector, a opção `Threshold` do `detect` não tem efeito: o repositório corta sempre em 0,5, valor fixo em `+helper/postprocess.m`. Filtre pelos `scores` depois do `detect`, como no exemplo do `.mat`.

Dois cuidados com o código antigo:

- O `importar_detector.m` salva a variável com o nome `det`, mas o `detector_pt.m` procura `detector`. Trocar só o arquivo dá erro. O exemplo acima já salva com o nome certo.
- O `conversor_onnx_mat.m` salva a rede crua, não um detector. A saída dela ainda precisa ser convertida em caixas. Ele também estica a imagem de 1280×720 para 640×640, o que fez o detector achar menos objetos no teste.

### 3. Arquivo `.pt`: chamar o Python

O MATLAB não abre `.pt`. Quem abre é o pacote `ultralytics`, do Python. Este caminho também serve para o YOLO26, que o repositório acima não cobre.

```matlab
pyenv(Version="C:\caminho\python.exe", ExecutionMode="OutOfProcess")   % uma vez por sessão

modelo  = py.ultralytics.YOLO('pesos/yolov8x_0605/best.pt');
saida   = cell(modelo.predict('teste.png', pyargs('conf', 0.6)));
achados = saida{1}.boxes;

xyxy   = double(achados.xyxy.cpu().numpy());            % [x1 y1 x2 y2]
caixas = [xyxy(:,1:2), xyxy(:,3:4) - xyxy(:,1:2)];      % formato do MATLAB
scores = double(achados.conf.cpu().numpy())';
indice = double(achados.cls.cpu().numpy())' + 1;        % o Python conta do zero
```

Use um Python em que `pip install ultralytics` já tenha sido feito e que seja compatível com a sua versão do MATLAB. O `detector_pt.m` tem, comentada, outra versão disso que grava a imagem em disco e chama o Python por `system`. Ela carrega o modelo de novo a cada imagem, o que é lento.

### 4. Dentro do Simulink

É como o `RoboCup_ARM.slx` funciona hoje. O bloco *MATLAB Function* não gera código para o detector, então chama uma função comum do MATLAB:

```matlab
function tipo = achar_tipo(rgb)
coder.extrinsic('detector_pt')
tipo = 0;                          % fixa o tamanho da saída antes da chamada
pos = zeros(1,3); estado = 0; angulo = 0;
[tipo, pos, estado, angulo] = detector_pt(zeros(1,3), rgb, zeros(720,1280));
end
```

O exemplo mostra só a forma da chamada. No modelo entram a posição da garra e a profundidade de verdade.

Dentro do `detector_pt.m`:

1. O detector é aberto uma vez só, porque está em uma variável `persistent`. Depois de trocar o `.mat`, rode `clear detector_pt`.
2. Ele descarta o que tem score menor que 0,6 e fica **só com o objeto de maior score**.
3. Ele converte a classe em um número, o tipo:

| Tipo | Objeto |
|---|---|
| 1 | lata |
| 2 | garrafa |
| 3 | spam |
| 4 | marcador |
| 5 | cubo verde ou roxo |
| 6 | cubo azul ou vermelho |

Para testar outro detector no robô, salve-o em um `.mat` com a variável `detector` e mude o nome do arquivo em `modelPath`. O `detector_pt.m` também tem caminhos `C:\Users\ROBOIME5\...` para os modelos 3D, que precisam ser ajustados em outro computador.
