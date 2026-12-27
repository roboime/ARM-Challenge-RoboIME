function r = avaliar_tipo(detector, pastaTeste, pastasTreino, limiarScore)
%AVALIAR_TIPO Mede se o detector acerta o TIPO dos objetos. Só isso.
%   r = avaliar_tipo(detector, pastaTeste)
%   r = avaliar_tipo(detector, pastaTeste, pastasTreino)
%   r = avaliar_tipo(detector, pastaTeste, pastasTreino, limiarScore)
%
%   pastaTeste   pasta com images/ e labels/, exportada do Roboflow no
%                formato YOLOv8.
%   pastasTreino células com as pastas já usadas no treino (train e valid).
%                Imagens de mesmo nome são puladas, porque o detector já as viu.
%   limiarScore  score mínimo. O padrão é 0.6, o mesmo do detector_pt.m.
%                Abaixo de 0.5 não tem efeito no YOLOv8 importado do ONNX.
%
%   Tipos, iguais aos do detector_pt.m:
%   1 lata, 2 garrafa, 3 spam, 4 marcador, 5 cubo verde/roxo, 6 cubo azul/vermelho

if nargin < 3, pastasTreino = {}; end
if nargin < 4, limiarScore = 0.6; end
if ~isempty(pastasTreino), pastasTreino = cellstr(pastasTreino); end

classes = {'blue_cube','bottle','can','green_cube', ...
           'marker','purple_cube','red_cube','spam'};
tipoDaClasse = [6 2 1 5 4 5 6 3];
nomes = {'lata','garrafa','spam','marcador','cubo_vd_rx','cubo_az_vm'};
IOU_MINIMO = 0.5;

vistas = {};
for k = 1:numel(pastasTreino)
    vistas = [vistas, nomes_originais(listar_imagens(pastasTreino{k}))]; %#ok<AGROW>
end

imagens = listar_imagens(pastaTeste);
if isempty(imagens)
    error('avaliar_tipo:semImagens', 'Nenhuma imagem em %s.', fullfile(pastaTeste, 'images'));
end
jaVista = ismember(nomes_originais(imagens), vistas);
imagens = imagens(~jaVista);
fprintf('%d imagens puladas por já terem sido usadas no treino, %d avaliadas.\n', ...
        sum(jaVista), numel(imagens));
if isempty(imagens)
    error('avaliar_tipo:nadaInedito', 'Não sobrou imagem inédita. Grave imagens novas.');
end

M = zeros(7);           % linhas: tipo real; colunas: tipo previsto; 7: nenhum
alvos = 0;  alvosCertos = 0;

for k = 1:numel(imagens)
    img = imread(fullfile(pastaTeste, 'images', imagens{k}));
    [~, base] = fileparts(imagens{k});
    [caixasReais, classesReais] = ler_rotulos(fullfile(pastaTeste, 'labels', [base '.txt']), ...
                                             size(img, 2), size(img, 1));
    tiposReais = reshape(tipoDaClasse(classesReais), [], 1);

    [caixas, scores, rotulos] = detect(detector, img, 'Threshold', limiarScore);
    % O YOLOv8 importado ignora Threshold e corta sempre em 0.5, então o corte é
    % refeito aqui para valer igual em todos os detectores.
    passa   = scores >= limiarScore;
    caixas  = caixas(passa, :);
    scores  = scores(passa);
    rotulos = rotulos(passa);

    [conhecida, indice] = ismember(lower(cellstr(rotulos)), classes);
    if ~all(conhecida)
        desconhecidos = cellstr(rotulos);
        error('avaliar_tipo:classe', 'O detector devolveu a classe desconhecida "%s".', ...
              desconhecidos{find(~conhecida, 1)});
    end
    tipos = reshape(tipoDaClasse(indice), [], 1);

    [Mk, alvoCerto] = contar_tipos(caixasReais, tiposReais, double(caixas), ...
                                   double(scores), tipos, IOU_MINIMO);
    M = M + Mk;
    if ~isnan(alvoCerto)
        alvos = alvos + 1;
        alvosCertos = alvosCertos + alvoCerto;
    end
end

total     = sum(M(1:6, :), 2);
certos    = diag(M(1:6, 1:6));
perdidos  = M(1:6, 7);
trocados  = total - certos - perdidos;

r.imagens        = numel(imagens);
r.matriz         = M;
r.acertoPorTipo  = certos ./ total;           % NaN se o tipo não aparece no teste
r.acertoGeral    = sum(certos) / sum(total);
r.trocados       = sum(trocados);
r.naoVistos      = sum(perdidos);
r.alarmesFalsos  = sum(M(7, 1:6));
r.acertoDoAlvo   = alvosCertos / alvos;       % NaN se nada foi detectado

fprintf('\n%-12s %8s %8s %8s %10s %8s\n', 'tipo', 'objetos', 'certos', 'trocados', 'nao_vistos', 'acerto');
for t = 1:6
    fprintf('%-12s %8d %8d %8d %10d %7.1f%%\n', nomes{t}, total(t), certos(t), ...
            trocados(t), perdidos(t), 100 * r.acertoPorTipo(t));
end
fprintf('\nAcerto geral de tipo: %.1f%% (%d de %d objetos)\n', ...
        100 * r.acertoGeral, sum(certos), sum(total));
fprintf('Acerto do alvo:       %.1f%% (%d de %d imagens com detecção)\n', ...
        100 * r.acertoDoAlvo, alvosCertos, alvos);
fprintf('Alarmes falsos:       %d\n', r.alarmesFalsos);
end

function arquivos = listar_imagens(pasta)
if exist(fullfile(pasta, 'images'), 'dir') ~= 7
    error('avaliar_tipo:pasta', 'Não achei a pasta %s.', fullfile(pasta, 'images'));
end
itens = [dir(fullfile(pasta, 'images', '*.png')); dir(fullfile(pasta, 'images', '*.jpg'))];
arquivos = reshape({itens.name}, 1, []);
end

function nomes = nomes_originais(arquivos)
% O Roboflow muda "x.png" para "x_png.rf.<código>.png", e o código muda a cada
% exportação. Aqui volta a ser só "x".
nomes = regexprep(arquivos, '\.rf\..*$', '');
nomes = regexprep(nomes, '[._](png|jpg|jpeg)$', '');
end

function [caixas, classes] = ler_rotulos(arquivo, largura, altura)
% Cada linha: classe xc yc w h, de 0 a 1. Polígonos viram o retângulo que os contém.
caixas = zeros(0, 4);  classes = zeros(0, 1);
if exist(arquivo, 'file') ~= 2
    error('avaliar_tipo:rotulo', 'Falta o rótulo %s.', arquivo);
end
linhas = strsplit(fileread(arquivo), sprintf('\n'));
for k = 1:numel(linhas)
    v = sscanf(linhas{k}, '%f')';
    if isempty(v), continue; end
    if numel(v) == 5
        caixa = [v(2) - v(4)/2, v(3) - v(5)/2, v(4), v(5)];
    else
        x = v(2:2:end);  y = v(3:2:end);
        caixa = [min(x), min(y), max(x) - min(x), max(y) - min(y)];
    end
    caixas(end+1, :)  = caixa .* [largura altura largura altura]; %#ok<AGROW>
    classes(end+1, 1) = v(1) + 1;                                 %#ok<AGROW>
end
end
