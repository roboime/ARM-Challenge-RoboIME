function detector = carregar_detector(arquivo)
%CARREGAR_DETECTOR Abre um detector de 2026 a partir de .mat ou .onnx.
%   O objeto devolvido é usado assim:
%       [caixas, scores, classes] = detect(detector, imagem)
%
%   .mat  : pega a variável do arquivo que contém o detector, seja qual for
%           o nome dela ("detector", "det"...).
%   .onnx : precisa do repositório da MathWorks
%           Pretrained-YOLOv8-Network-For-Object-Detection no path.

% Mesma ordem do data.yaml usado no treino. Trocar a ordem troca os rótulos.
classes = {'blue_cube','bottle','can','green_cube', ...
           'marker','purple_cube','red_cube','spam'};

[~, ~, extensao] = fileparts(arquivo);

switch lower(extensao)
    case '.mat'
        dados = load(arquivo);
        nomes = fieldnames(dados);
        for k = 1:numel(nomes)
            if ismethod(dados.(nomes{k}), 'detect')
                detector = dados.(nomes{k});
                return
            end
        end
        error('carregar_detector:semDetector', ...
              ['Nenhuma variável de %s tem o método detect. Se for um detector, ' ...
               'falta instalar a toolbox ou pôr no path o repositório que o criou.'], arquivo);

    case '.onnx'
        if exist('importYOLOv8Model', 'file') ~= 2
            error('carregar_detector:semRepositorio', ...
                  'Adicione ao path o repositório Pretrained-YOLOv8-Network-For-Object-Detection.');
        end
        rede = importYOLOv8Model(arquivo);
        detector = yolov8ObjectDetector(rede, classes);

    otherwise
        error('carregar_detector:formato', 'Use .mat ou .onnx. Para .pt, veja o README.');
end
end
