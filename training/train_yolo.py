import argparse
import os
import shutil
import zipfile
import yaml
import sympy
import sympy.logic
import sympy.logic.boolalg
from ultralytics import YOLO

# Biztosítja a SymPy almodulok elérhetőségét a futtatási környezetben
sympy.logic = sympy.logic
sympy.logic.boolalg = sympy.logic.boolalg


def prepare_dataset(zip_path: str, ds_dir: str) -> str:
    """Kicsomagolja az adathalmazt (ha szükséges), és frissíti a data.yaml útvonalait."""
    os.makedirs(ds_dir, exist_ok=True)
    if zip_path and os.path.exists(zip_path) and not os.listdir(ds_dir):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ds_dir)

    yaml_path = None
    for root, _, fnames in os.walk(ds_dir):
        if "data.yaml" in fnames:
            yaml_path = os.path.join(root, "data.yaml")
            break

    if yaml_path is None:
        raise FileNotFoundError(f"Nem található data.yaml itt: {ds_dir}")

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

    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n betanítása és kiértékelése (VAL / TEST).")
    parser.add_argument("--zip-path", default="szakdolgozat.v7i.yolov8.zip", help="Adathalmaz ZIP útvonala")
    parser.add_argument("--ds-dir", default="dataset3", help="Kicsomagolt adathalmaz könyvtára")
    parser.add_argument("--out-proj", default="runs/detect", help="Kimeneti projektkönyvtár")
    parser.add_argument("--base-weights", default="yolov8n.pt", help="Kiinduló előtanított súlyfájl")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--make-zip", action="store_true", help="Létrehozza a yolo_eredmenyek.zip archívumot")
    args = parser.parse_args()

    print(f"SymPy verzió: {sympy.__version__} | logic OK: {hasattr(sympy, 'logic')}")
    yaml_path = prepare_dataset(args.zip_path, args.ds_dir)

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print("Osztályok:", cfg.get("names"))

    run_name = "szakdolgozat_yolo_vegleges"
    model = YOLO(args.base_weights)
    model.train(
        data=yaml_path,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.3,
        close_mosaic=15,
        project=args.out_proj,
        name=run_name,
        exist_ok=True,
    )

    best_weights = os.path.join(args.out_proj, run_name, "weights", "best.pt")
    best = YOLO(best_weights)
    val_m = best.val(
        data=yaml_path,
        split="val",
        project=args.out_proj,
        name="szakdolgozat_vegleges_val",
        exist_ok=True,
    )
    test_m = best.val(
        data=yaml_path,
        split="test",
        project=args.out_proj,
        name="szakdolgozat_vegleges_test",
        exist_ok=True,
    )

    print("\n=== EREDMÉNYEK A SZAKDOLGOZATHOZ ===")
    print(
        f"VAL  -> P={val_m.box.mp:.4f}, R={val_m.box.mr:.4f}, "
        f"mAP@0.5={val_m.box.map50:.4f}, mAP@0.5:0.95={val_m.box.map:.4f}"
    )
    print(
        f"TEST -> P={test_m.box.mp:.4f}, R={test_m.box.mr:.4f}, "
        f"mAP@0.5={test_m.box.map50:.4f}, mAP@0.5:0.95={test_m.box.map:.4f}"
    )

    if args.make_zip and os.path.exists(best_weights):
        archive_base = os.path.splitext(args.out_proj)[0] + "_eredmenyek"
        zip_out = shutil.make_archive(archive_base, "zip", args.out_proj)
        print("Archívum elkészült:", zip_out)


if __name__ == "__main__":
    main()
