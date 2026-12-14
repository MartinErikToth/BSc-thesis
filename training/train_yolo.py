"""YOLOv8n közlekedésitábla-felismerő modell tanítása és kiértékelése.

Szakdolgozat: Mesterséges intelligenciával támogatott autonóm gépjármű
megvalósítása Webots-SUMO forgalomszimulációs környezetben.

Futtatás (Google Colab, T4 GPU):
    1. Töltsd fel a Roboflow-exportot (szakdolgozat.v7i.yolov8.zip) a /content mappába.
    2. pip install ultralytics
    3. python -u train_yolo.py

Kimenet: /content/runs/detect/szakdolgozat_yolo_vegleges/weights/best.pt
"""

import os
import zipfile

import yaml
import sympy
import sympy.logic
import sympy.logic.boolalg

# Colab-kompatibilitási kerülőmegoldás: a sympy.logic modul explicit betöltése
sympy.logic = sympy.logic
sympy.logic.boolalg = sympy.logic.boolalg
print("SymPy verzió:", sympy.__version__, "| logic OK:", hasattr(sympy, "logic"))

from ultralytics import YOLO

# --- Beállítások -----------------------------------------------------------
ZIP_PATH = "/content/szakdolgozat.v7i.yolov8.zip"   # Roboflow YOLOv8 export
DS_DIR = "/content/dataset3"                        # kicsomagolás helye
OUT_PROJ = "/content/runs/detect"                   # kimeneti mappa
RUN_NAME = "szakdolgozat_yolo_vegleges"


def main():
    # 1. Kicsomagolás (ha még nincs kicsomagolva)
    os.makedirs(DS_DIR, exist_ok=True)
    if not os.listdir(DS_DIR):
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(DS_DIR)

    # 2. data.yaml megkeresése és útvonalak javítása
    yaml_path = None
    for root, _, fnames in os.walk(DS_DIR):
        if "data.yaml" in fnames:
            yaml_path = os.path.join(root, "data.yaml")
            break
    if yaml_path is None:
        raise FileNotFoundError("Nem található data.yaml a kicsomagolt adatkészletben!")

    ds_root = os.path.dirname(yaml_path)
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    val_folder = "valid/images" if os.path.exists(os.path.join(ds_root, "valid")) else "val/images"
    cfg["path"] = ds_root
    cfg["train"] = "train/images"
    cfg["val"] = val_folder
    cfg["test"] = "test/images"

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    print("Osztályok:", cfg["names"])

    # 3. Tanítás GPU-n (exist_ok=True, hogy ne hozzon létre új mappaszámot)
    model = YOLO("yolov8n.pt")
    model.train(
        data=yaml_path,
        epochs=80,
        patience=25,
        imgsz=800,          # jobb felbontás a 15-25 pixeles táblákhoz
        batch=16,
        device=0,
        fliplr=0.0,         # KRITIKUS: ne tükrözze a táblákat!
        flipud=0.0,
        mosaic=0.3,         # kevésbé aprózza fel a kicsi táblákat
        close_mosaic=15,
        project=OUT_PROJ,
        name=RUN_NAME,
        exist_ok=True,
    )

    # 4. Kiértékelés VAL és TEST halmazon
    best = YOLO(os.path.join(OUT_PROJ, RUN_NAME, "weights", "best.pt"))
    val_m = best.val(data=yaml_path, split="val", project=OUT_PROJ,
                     name="szakdolgozat_vegleges_val", exist_ok=True)
    test_m = best.val(data=yaml_path, split="test", project=OUT_PROJ,
                      name="szakdolgozat_vegleges_test", exist_ok=True)

    print("\n=== EREDMÉNYEK A SZAKDOLGOZATHOZ ===")
    print(f"VAL  -> P={val_m.box.mp:.4f}, R={val_m.box.mr:.4f}, "
          f"mAP@0.5={val_m.box.map50:.4f}, mAP@0.5:0.95={val_m.box.map:.4f}")
    print(f"TEST -> P={test_m.box.mp:.4f}, R={test_m.box.mr:.4f}, "
          f"mAP@0.5={test_m.box.map50:.4f}, mAP@0.5:0.95={test_m.box.map:.4f}")


if __name__ == "__main__":
    main()
