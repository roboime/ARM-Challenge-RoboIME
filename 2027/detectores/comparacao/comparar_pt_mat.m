function r = comparar_pt_mat(arquivoPt, modelo, pastaImagens, limiar, python)
%COMPARAR_PT_MAT Mede o que muda quando um best.pt vira detector do MATLAB.
%   r = comparar_pt_mat('best.pt', 'best.onnx', 'pasta')
%   r = comparar_pt_mat('best.pt', 'detector.mat', 'pasta', 0.6, 'C:\...\python.exe')
%
%   arquivoPt     pesos treinados no Python (ultralytics).
%   modelo        .onnx exportado do MESMO best.pt: é importado, salvo como
%                 best_matlab.mat e reaberto, para testar o .mat de verdade.
%                 Também aceita um .mat pronto ou o próprio detector.
%   pastaImagens  pasta com as imagens, ou exportação YOLOv8 do Roboflow com
%                 images/ e labels/. Com labels/, mede também os acertos.
%   limiar        score mínimo, de 0.5 em diante. Padrão 0.6, o do detector_pt.m.
%   python        Python que tem o pacote ultralytics. Padrão 'python'.
%
%   Os dois lados recebem os mesmos arquivos de imagem, com o mesmo tamanho de
%   entrada e o mesmo NMS (0.45). As imagens podem ser as do treino, porque aqui
%   se compara um modelo com ele mesmo, e não a qualidade dele.

if nargin < 4 || isempty(limiar), limiar = 0.6; end
if nargin < 5, python = 'python'; end
arquivoPt = char(arquivoPt);  pastaImagens = char(pastaImagens);  python = char(python);
IOU_MINIMO = 0.5;
if limiar < 0.5
    error('comparar:limiar', 'O YOLOv8 da MathWorks corta em 0.5; use limiar >= 0.5.');
end
if exist(arquivoPt, 'file') ~= 2
    error('comparar:pt', 'Não achei %s.', arquivoPt);
end

[imagens, rotulos] = listar_imagens(pastaImagens);
n = numel(imagens);

fprintf('1/3 Rodando o .pt no Python em %d imagens...\n', n);
[detPt, classes, entradaPt, msPt] = rodar_python(python, arquivoPt, imagens);

fprintf('2/3 Abrindo o detector do MATLAB...\n');
detector = abrir_detector(modelo, classes, entradaPt);
conferir_modelo(detector, classes, entradaPt);

fprintf('3/3 Rodando o detector do MATLAB...\n');
detMat = zeros(0, 7);
tempos = zeros(n, 1);
for k = 1:n
    img = imread(imagens{k});
    if size(img, 3) == 1, img = repmat(img, [1 1 3]); end
    t = tic;
    [caixas, scores, nomes] = detect(detector, img, 'Threshold', 0.5);
    tempos(k) = 1000 * toc(t);
    if isempty(scores), continue; end
    [~, c] = ismember(cellstr(nomes), classes);
    detMat = [detMat; repmat(k, numel(scores), 1), c(:), double(scores(:)), double(caixas)]; %#ok<AGROW>
end

% ---- Os dois modelos concordam? ----
% Os pares são formados com score >= 0.5, para ver também quem só cruzou o limiar.
pares = zeros(0, 5);                    % score pt, score mat, IoU, classe pt, classe mat
alvoIgual = 0;
divergentes = false(n, 1);
soPt = 0;  soMat = 0;
for k = 1:n
    a = detPt(detPt(:,1) == k, :);
    b = detMat(detMat(:,1) == k, :);
    [ia, ib, v] = casar(a, b, IOU_MINIMO);
    pares = [pares; a(ia,3), b(ib,3), v, a(ia,2), b(ib,2)]; %#ok<AGROW>

    passaA = a(:,3) >= limiar;
    passaB = b(:,3) >= limiar;
    parA = zeros(size(a,1), 1);  parA(ia) = ib;
    parB = zeros(size(b,1), 1);  parB(ib) = ia;
    perdeu = 0;  ganhou = 0;
    for d = find(passaA)'
        perdeu = perdeu + ~(parA(d) > 0 && passaB(parA(d)));
    end
    for d = find(passaB)'
        ganhou = ganhou + ~(parB(d) > 0 && passaA(parB(d)));
    end
    soPt = soPt + perdeu;
    soMat = soMat + ganhou;

    igual = mesmo_alvo(a(passaA,:), b(passaB,:), IOU_MINIMO);
    alvoIgual = alvoIgual + igual;
    trocou = any(a(ia,2) ~= b(ib,2));
    divergentes(k) = ~igual || perdeu > 0 || ganhou > 0 || trocou;
end

r.imagens         = n;
r.limiar          = limiar;
r.deteccoesPt     = sum(detPt(:,3) >= limiar);
r.deteccoesMat    = sum(detMat(:,3) >= limiar);
r.soNoPt          = soPt;
r.soNoMat         = soMat;
r.classesTrocadas = sum(pares(:,4) ~= pares(:,5));
r.difScoreMedia   = mean(abs(pares(:,1) - pares(:,2)));
r.difScoreMaxima  = max([abs(pares(:,1) - pares(:,2)); 0]);
r.iouMedio        = mean(pares(:,3));
r.alvoIgual       = alvoIgual / n;
r.msPt            = msPt;
r.msMat           = mean(tempos(min(2, n):end));    % a 1ª imagem inclui o aquecimento
r.imagensDivergentes = imagens(divergentes);

fprintf('\n===== Os dois concordam? (score >= %.2f) =====\n', limiar);
fprintf('Detecções:                      .pt %d | MATLAB %d\n', r.deteccoesPt, r.deteccoesMat);
fprintf('Só o .pt viu:                   %d\n', soPt);
fprintf('Só o MATLAB viu:                %d\n', soMat);
fprintf('Mesma caixa, classe diferente:  %d\n', r.classesTrocadas);
fprintf('Diferença de score:             média %.4f, máxima %.4f\n', r.difScoreMedia, r.difScoreMaxima);
fprintf('Sobreposição média das caixas:  %.3f (1 = idênticas)\n', r.iouMedio);
fprintf('Robô escolheria o mesmo objeto: %d de %d imagens (%.1f%%)\n', alvoIgual, n, 100 * r.alvoIgual);
fprintf('Tempo por imagem:               .pt %.0f ms | MATLAB %.0f ms\n', r.msPt, r.msMat);

% ---- Quem acerta mais? Só com gabarito. ----
if ~isempty(rotulos)
    gabarito = ler_gabarito(rotulos, imagens);
    r.acertosPt  = medir(detPt(detPt(:,3) >= limiar, :), gabarito, n, IOU_MINIMO);
    r.acertosMat = medir(detMat(detMat(:,3) >= limiar, :), gabarito, n, IOU_MINIMO);
    fprintf('\n===== Quem acerta mais? (%d objetos anotados) =====\n', size(gabarito, 1));
    fprintf('%-34s %8s %8s\n', '', '.pt', 'MATLAB');
    fprintf('%-34s %7.1f%% %7.1f%%\n', 'Objetos achados com classe certa', ...
            100 * r.acertosPt.recall, 100 * r.acertosMat.recall);
    fprintf('%-34s %7.1f%% %7.1f%%\n', 'Detecções que estão certas', ...
            100 * r.acertosPt.precisao, 100 * r.acertosMat.precisao);
else
    fprintf('\nSem pasta labels/: não dá para dizer quem acerta mais, só se concordam.\n');
end

if any(divergentes)
    fprintf('\nImagens em que houve diferença: %d. Veja r.imagensDivergentes.\n', sum(divergentes));
end
end

% -------------------------------------------------------------------------
function [imagens, rotulos] = listar_imagens(pasta)
rotulos = '';
if exist(fullfile(pasta, 'images'), 'dir') == 7
    if exist(fullfile(pasta, 'labels'), 'dir') == 7, rotulos = fullfile(pasta, 'labels'); end
    pasta = fullfile(pasta, 'images');
end
itens = [dir(fullfile(pasta, '*.png')); dir(fullfile(pasta, '*.jpg')); dir(fullfile(pasta, '*.jpeg'))];
if isempty(itens)
    error('comparar:imagens', 'Nenhuma imagem .png ou .jpg em %s.', pasta);
end
imagens = cellfun(@(f) fullfile(pasta, f), {itens.name}', 'UniformOutput', false);
end

function [det, classes, entrada, ms] = rodar_python(python, arquivoPt, imagens)
saida = tempname;
mkdir(saida);
limpar = onCleanup(@() rmdir(saida, 's'));
lista = fullfile(saida, 'lista.txt');
f = fopen(lista, 'w', 'n', 'UTF-8');
fprintf(f, '%s\n', imagens{:});
fclose(f);

script = fullfile(fileparts(mfilename('fullpath')), 'prever_pt.py');
if any(python == ' '), python = ['"' python '"']; end
[erro, texto] = system(sprintf('%s "%s" "%s" "%s" "%s"', python, script, arquivoPt, lista, saida));
if erro ~= 0
    error('comparar:python', ['O Python falhou. Confira se "%s" é o Python certo e se tem ' ...
          'o pacote ultralytics (pip install ultralytics).\n%s'], python, texto);
end

arquivo = fullfile(saida, 'deteccoes_pt.csv');
det = zeros(0, 7);
info = dir(arquivo);
if info.bytes > 0, det = csvread(arquivo); end %#ok<CSVRD>
classes = strsplit(strtrim(fileread(fullfile(saida, 'classes_pt.txt'))), sprintf('\n'));
classes = strtrim(classes(:));
v = sscanf(fileread(fullfile(saida, 'info_pt.txt')), '%f');
entrada = v(1);
ms = v(2);
end

function detector = abrir_detector(modelo, classes, entradaPt)
if isa(modelo, 'function_handle')       % monta o detector com as classes do .pt
    detector = modelo(classes, entradaPt);
    return
end
if ~ischar(modelo) && ~isa(modelo, 'string')
    detector = modelo;
    return
end
modelo = char(modelo);
[pasta, nome, extensao] = fileparts(modelo);
if strcmpi(extensao, '.onnx')
    if exist('importYOLOv8Model', 'file') ~= 2
        error('comparar:repositorio', ['Baixe o repositório Pretrained-YOLOv8-Network-For-' ...
              'Object-Detection da MathWorks e use addpath na pasta dele.']);
    end
    detector = yolov8ObjectDetector(importYOLOv8Model(modelo), classes);
    modelo = fullfile(pasta, [nome '_matlab.mat']);
    save(modelo, 'detector', '-v7.3');
    fprintf('    Detector salvo em %s\n', modelo);
end
dados = load(modelo);
nomes = fieldnames(dados);
for k = 1:numel(nomes)
    if ismethod(dados.(nomes{k}), 'detect')
        detector = dados.(nomes{k});
        return
    end
end
error('comparar:mat', ['Nenhuma variável de %s tem o método detect. Pode ser uma rede crua ' ...
      'ou faltar no path o código que criou o detector.'], modelo);
end

function conferir_modelo(detector, classes, entradaPt)
doMat = cellstr(detector.ClassNames);
if ~isempty(setxor(doMat(:), classes))
    error('comparar:classes', ['As classes não batem, então não são o mesmo modelo.\n' ...
          '.pt:    %s\nMATLAB: %s'], strjoin(classes', ', '), strjoin(doMat(:)', ', '));
end
entradaMat = detector.InputSize(1:2);
if any(entradaMat ~= entradaPt)
    warning('comparar:entrada', ['O .pt foi treinado em %d px e o detector do MATLAB usa ' ...
            '%dx%d. Parte da diferença virá daí.'], entradaPt, entradaMat(1), entradaMat(2));
end
end

function [ia, ib, v] = casar(a, b, iouMinimo)
% Forma pares pela maior sobreposição, sem olhar a classe.
ia = zeros(0,1);  ib = zeros(0,1);  v = zeros(0,1);
if isempty(a) || isempty(b), return; end
M = matriz_iou(a(:,4:7), b(:,4:7));
while true
    [m, p] = max(M(:));
    if m < iouMinimo, return; end
    [i, j] = ind2sub(size(M), p);
    ia(end+1,1) = i;  ib(end+1,1) = j;  v(end+1,1) = m; %#ok<AGROW>
    M(i,:) = -1;  M(:,j) = -1;
end
end

function M = matriz_iou(a, b)
M = zeros(size(a,1), size(b,1));
for i = 1:size(a,1)
    w = min(a(i,1)+a(i,3), b(:,1)+b(:,3)) - max(a(i,1), b(:,1));
    h = min(a(i,2)+a(i,4), b(:,2)+b(:,4)) - max(a(i,2), b(:,2));
    inter = max(w, 0) .* max(h, 0);
    M(i,:) = (inter ./ (a(i,3)*a(i,4) + b(:,3).*b(:,4) - inter))';
end
end

function igual = mesmo_alvo(a, b, iouMinimo)
% O detector_pt.m fica só com a detecção de maior score.
if isempty(a) || isempty(b)
    igual = isempty(a) && isempty(b);
    return
end
[~, i] = max(a(:,3));
[~, j] = max(b(:,3));
igual = a(i,2) == b(j,2) && matriz_iou(a(i,4:7), b(j,4:7)) >= iouMinimo;
end

function g = ler_gabarito(pasta, imagens)
% Colunas: imagem, classe, x, y, largura, altura.
g = zeros(0, 6);
for k = 1:numel(imagens)
    [~, base] = fileparts(imagens{k});
    arquivo = fullfile(pasta, [base '.txt']);
    if exist(arquivo, 'file') ~= 2, continue; end     % imagem sem objeto
    info = imfinfo(imagens{k});
    escala = [info(1).Width, info(1).Height, info(1).Width, info(1).Height];
    linhas = strsplit(fileread(arquivo), sprintf('\n'));
    for m = 1:numel(linhas)
        v = sscanf(linhas{m}, '%f')';
        if isempty(v), continue; end
        if numel(v) == 5
            caixa = [v(2)-v(4)/2, v(3)-v(5)/2, v(4), v(5)];
        else                                           % polígono
            x = v(2:2:end);  y = v(3:2:end);
            caixa = [min(x), min(y), max(x)-min(x), max(y)-min(y)];
        end
        g(end+1,:) = [k, v(1)+1, caixa .* escala]; %#ok<AGROW>
    end
end
end

function m = medir(det, gabarito, n, iouMinimo)
certas = 0;
for k = 1:n
    d = sortrows(det(det(:,1) == k, :), -3);
    g = gabarito(gabarito(:,1) == k, :);
    livre = true(size(g,1), 1);
    for i = 1:size(d,1)
        pode = find(livre & g(:,2) == d(i,2));
        if isempty(pode), continue; end
        [v, j] = max(matriz_iou(d(i,4:7), g(pode,3:6)));
        if v >= iouMinimo
            livre(pode(j)) = false;
            certas = certas + 1;
        end
    end
end
m.recall   = certas / size(gabarito, 1);
m.precisao = certas / size(det, 1);
end
