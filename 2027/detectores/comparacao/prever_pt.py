"""Roda um best.pt numa lista de imagens e grava as detecções em texto.

Quem chama é o comparar_pt_mat.m. Uso manual:
    python prever_pt.py best.pt lista.txt pasta_saida
"""
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

SCORE_MINIMO = 0.5   # corte fixo do YOLOv8 da MathWorks
IOU_NMS = 0.45       # NMS do YOLOv8 da MathWorks


def main(pesos, lista, saida):
    saida = Path(saida)
    imagens = Path(lista).read_text(encoding="utf-8").splitlines()
    modelo = YOLO(pesos)
    imgsz = modelo.overrides.get("imgsz", 640)
    if isinstance(imgsz, (list, tuple)):
        imgsz = max(imgsz)

    linhas = []
    tempos = []
    for i, imagem in enumerate(imagens, start=1):
        r = modelo.predict(imagem, imgsz=imgsz, conf=SCORE_MINIMO, iou=IOU_NMS, verbose=False)[0]
        tempos.append(sum(r.speed.values()))
        for (x1, y1, x2, y2), score, classe in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()
        ):
            # imagem e classe contam a partir de 1, como no MATLAB
            linhas.append([i, int(classe) + 1, score, x1, y1, x2 - x1, y2 - y1])

    with open(saida / "deteccoes_pt.csv", "w", newline="") as f:
        csv.writer(f).writerows(linhas)
    nomes = [modelo.names[k] for k in sorted(modelo.names)]
    (saida / "classes_pt.txt").write_text("\n".join(nomes), encoding="utf-8")
    uteis = tempos[1:] or tempos   # a primeira imagem inclui o aquecimento
    (saida / "info_pt.txt").write_text(f"{imgsz} {sum(uteis) / len(uteis):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
