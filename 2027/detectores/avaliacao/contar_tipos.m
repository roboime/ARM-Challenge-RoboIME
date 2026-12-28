function [M, alvoCerto] = contar_tipos(caixasReais, tiposReais, caixas, scores, tipos, iouMinimo)
%CONTAR_TIPOS Compara as detecções de uma imagem com o gabarito.
%   Caixas em [x y w h]. A caixa só serve para saber de qual objeto a detecção
%   está falando; a posição não entra na nota.
%
%   M          7x7: linha = tipo real, coluna = tipo previsto.
%              Linha 7 = alarme falso, coluna 7 = objeto não visto.
%   alvoCerto  1 se a detecção de maior score, que é a única que o detector_pt.m
%              usa, está sobre um objeto e com o tipo certo. 0 se não. NaN se
%              não houve detecção.

M = zeros(7);
alvoCerto = NaN;
livre = true(size(caixasReais, 1), 1);
[~, ordem] = sort(scores, 'descend');

for n = 1:numel(ordem)
    d = ordem(n);
    melhor = 0;  melhorIou = 0;
    for g = find(livre)'
        v = iou(caixas(d, :), caixasReais(g, :));
        if v >= iouMinimo && v > melhorIou
            melhor = g;  melhorIou = v;
        end
    end
    if melhor > 0
        livre(melhor) = false;
        real = tiposReais(melhor);
    else
        real = 7;
    end
    M(real, tipos(d)) = M(real, tipos(d)) + 1;
    if n == 1
        alvoCerto = double(real == tipos(d));
    end
end

for g = find(livre)'
    M(tiposReais(g), 7) = M(tiposReais(g), 7) + 1;
end
end

function v = iou(a, b)
w = min(a(1)+a(3), b(1)+b(3)) - max(a(1), b(1));
h = min(a(2)+a(4), b(2)+b(4)) - max(a(2), b(2));
if w <= 0 || h <= 0
    v = 0;
else
    v = w*h / (a(3)*a(4) + b(3)*b(4) - w*h);
end
end
