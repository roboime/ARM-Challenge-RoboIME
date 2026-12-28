function resumo = testar_todos(pastaPesos, pastaImagens, python)
%TESTAR_TODOS Compara cada best.pt com os dois caminhos até o MATLAB.
%   resumo = testar_todos('C:\pesos', 'C:\imagens')
%
%   pastaPesos tem uma subpasta por modelo, cada uma com um .pt e um .onnx do
%   mesmo treino. Dê um nome diferente a cada .onnx: o importador cria uma pasta
%   +nome com as camadas geradas, e nomes iguais se misturam.
%
%   Caminho 1: importYOLOv8Model + yolov8ObjectDetector, da MathWorks.
%   Caminho 2: importNetworkFromONNX como no conversor_onnx_mat.m da equipe.
%   Uma falha em um caminho é anotada e não interrompe os outros.

if nargin < 3, python = 'python'; end
itens = dir(pastaPesos);
itens = itens([itens.isdir] & ~ismember({itens.name}, {'.', '..'}));
caminhos = {'mathworks', 'conversor'};
resumo = struct('modelo', {}, 'caminho', {}, 'erro', {}, 'resultado', {});

for c = 1:2
    for k = 1:numel(itens)
        pasta = fullfile(pastaPesos, itens(k).name);
        pt = dir(fullfile(pasta, '*.pt'));
        onnx = dir(fullfile(pasta, '*.onnx'));
        if numel(pt) ~= 1 || numel(onnx) ~= 1, continue; end
        pt = fullfile(pasta, pt.name);
        onnx = fullfile(pasta, onnx.name);
        fprintf('\n######## %s | %s ########\n', itens(k).name, caminhos{c});
        s = struct('modelo', itens(k).name, 'caminho', caminhos{c}, 'erro', '', 'resultado', []);
        try
            if c == 1
                modelo = onnx;
            else
                modelo = @(classes, entrada) pelo_conversor(onnx, classes, entrada);
            end
            s.resultado = comparar_pt_mat(pt, modelo, pastaImagens, 0.6, python);
        catch e
            s.erro = e.message;
            fprintf('FALHOU: %s\n', e.message);
        end
        resumo(end+1) = s; %#ok<AGROW>
        save(fullfile(pastaPesos, 'resumo.mat'), 'resumo');
    end
end
end

function detector = pelo_conversor(onnx, classes, entrada)
% Mesmas opções do conversor_onnx_mat.m. Salva e reabre, para testar o .mat.
net = importNetworkFromONNX(onnx, 'InputDataFormats', 'BCSS', 'OutputDataFormats', 'BC');
[pasta, nome] = fileparts(onnx);
arquivo = fullfile(pasta, [nome '_conversor.mat']);
save(arquivo, 'net', '-v7.3');
dados = load(arquivo);
detector = DetectorRedeCrua(dados.net, classes, entrada);
end
