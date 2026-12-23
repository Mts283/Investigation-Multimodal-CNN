from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    for info in zf.infolist():
        target_path = (dest_root / info.filename).resolve()
        try:
            target_path.relative_to(dest_root)
        except ValueError as exc:
            raise ValueError(f"Entrada ZIP insegura detectada: {info.filename!r}") from exc
    zf.extractall(dest_root)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Descarga y extrae el dataset UPMC Food-101 desde Hugging Face.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data",
        help="Directorio raíz de datos (se crearán raw/ y upmc_food101/).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="kkim0451/UPMC-Food101",
        help="ID del repositorio en Hugging Face Datasets.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    extract_dir = data_dir / "upmc_food101"
    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    zip_path = raw_dir / "UPMC-Food-101.zip"
    if not zip_path.exists():
        print(f"Descargando UPMC-Food-101.zip desde Hugging Face ({args.repo_id})...")
        downloaded = hf_hub_download(
            repo_id=str(args.repo_id),
            filename="UPMC-Food-101.zip",
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
        zip_path = Path(downloaded)
    print(f"Zip listo en: {zip_path} ({zip_path.stat().st_size / (1024**3):.2f} GB)")

    marker = extract_dir / ".extracted_ok"
    if not marker.exists():
        print(f"Extrayendo en {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            _safe_extract_zip(zf, extract_dir)
        marker.write_text("ok", encoding="utf-8")
        print("Extracción completada.")
    else:
        print("Dataset ya extraído previamente.")

    print("\n--- Primeros archivos y carpetas en upmc_food101 ---")
    csv_paths: list[Path] = []
    for root_str, dirnames, filenames in os.walk(extract_dir):
        root_p = Path(root_str)
        rel_dir = root_p.relative_to(extract_dir)
        depth = len(rel_dir.parts)
        dirnames.sort()
        filenames.sort()
        if depth < 3:
            for dname in dirnames:
                print(f"  DIR : {rel_dir / dname}")
            for fname in filenames:
                fpath = root_p / fname
                print(f"  FILE: {rel_dir / fname} ({fpath.stat().st_size} bytes)")
        for fname in filenames:
            if fname.lower().endswith(".csv"):
                csv_paths.append(root_p / fname)

    print("\n--- Muestra de CSVs encontrados ---")
    for csv_p in sorted(csv_paths):
        print(f"\nCSV: {csv_p.relative_to(extract_dir)}")
        with open(csv_p, "r", encoding="utf-8", errors="replace") as f:
            for i in range(6):
                line = f.readline()
                if not line:
                    break
                print(f"  [{i}] {line.rstrip()[:200]}")


if __name__ == "__main__":
    main()
