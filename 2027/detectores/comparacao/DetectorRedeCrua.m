classdef DetectorRedeCrua < handle
%DETECTORREDECRUA Dá um detect à rede crua salva pelo conversor_onnx_mat.m.
%   d = DetectorRedeCrua(net, classes)
%   [caixas, scores, nomes] = detect(d, imagem)
%
%   A imagem é preparada como no conversor_onnx_mat.m: esticada para o tamanho
%   de entrada, sem manter a proporção, e dividida por 255. A saída do YOLOv8,
%   (4 + classes) x candidatos, vira caixas aqui, porque o conversor não faz isso.

properties
    Network
    ClassNames
    InputSize = [640 640 3]
end

methods
    function d = DetectorRedeCrua(net, classes, entrada)
        d.Network = net;
        d.ClassNames = classes(:);
        if nargin > 2, d.InputSize = [entrada entrada 3]; end
    end

    function [caixas, scores, nomes] = detect(d, imagem, varargin)
        limiar = 0.5;
        if numel(varargin) == 2, limiar = varargin{2}; end     % 'Threshold', valor
        lado = d.InputSize(1);
        x = single(imresize(imagem, [lado lado])) / 255;    % igual ao im2single para uint8
        y = predict(d.Network, x);
        if isa(y, 'dlarray'), y = extractdata(y); end
        y = squeeze(double(gather(y)));

        campos = 4 + numel(d.ClassNames);
        if size(y, 1) ~= campos, y = y'; end
        if size(y, 1) ~= campos
            error('DetectorRedeCrua:saida', 'Saída %s; esperava %d x candidatos.', ...
                  mat2str(size(y)), campos);
        end

        [s, c] = max(y(5:end, :), [], 1);
        passa = s > limiar;
        s = s(passa)';  c = c(passa)';  b = y(1:4, passa)';
        caixas = [b(:,1) - b(:,3)/2, b(:,2) - b(:,4)/2, b(:,3), b(:,4)];
        fica = suprimir(caixas, s, c, 0.45);
        caixas = caixas(fica, :);  scores = s(fica);
        nomes = d.ClassNames(c(fica));

        escala = [size(imagem, 2), size(imagem, 1)] / lado;     % volta à imagem original
        caixas = caixas .* repmat([escala escala], size(caixas, 1), 1);
    end
end
end

function fica = suprimir(b, s, c, limite)
% NMS por classe.
[~, ordem] = sort(s, 'descend');
fica = zeros(0, 1);
while ~isempty(ordem)
    i = ordem(1);
    fica(end+1, 1) = i; %#ok<AGROW>
    r = ordem(2:end);
    w = max(min(b(i,1)+b(i,3), b(r,1)+b(r,3)) - max(b(i,1), b(r,1)), 0);
    h = max(min(b(i,2)+b(i,4), b(r,2)+b(r,4)) - max(b(i,2), b(r,2)), 0);
    v = w .* h ./ (b(i,3)*b(i,4) + b(r,3).*b(r,4) - w.*h);
    ordem = r(~(v > limite & c(r) == c(i)));
end
end
