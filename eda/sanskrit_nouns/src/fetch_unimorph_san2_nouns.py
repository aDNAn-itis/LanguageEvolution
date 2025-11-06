
from pathlib import Path
import urllib.request
import zipfile


SAN_REPO_URL = "https://raw.githubusercontent.com/unimorph/san/master/san2.zip"


def ensure_directory_exists(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)


def download(url: str, destination_file: Path) -> Path:    
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, destination_file.open("wb") as out:
        out.write(response.read())
    return destination_file


def unzip_san2(zip_path: Path, extract_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return (extract_dir / "san2").resolve()


def filter_noun_lines(input_file: Path, output_file: Path) -> int:
    num_kept = 0
    with input_file.open("r", encoding="utf-8", newline="") as inp, output_file.open(
        "w", encoding="utf-8", newline=""
    ) as out:
        for raw_line in inp:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                # Unexpected line shape; skip defensively
                continue
            features = parts[-1]
            # Keep only lines where the rightmost column begins with 'N'
            if features.startswith("N"):
                out.write(line + "\n")
                num_kept += 1
    return num_kept


def main() -> None:
    # Base directory: this script lives in eda/sanskrit_nouns/, data folder is sibling 'data'
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "data"
    ensure_directory_exists(data_dir)

    zip_path = data_dir / "san2.zip"
    output_tsv = data_dir / "san2_nouns.tsv"

    print(f"Downloading san2.zip to: {zip_path}")
    download(SAN_REPO_URL, zip_path)

    print(f"Unzipping: {zip_path} -> {data_dir}")
    extracted_san2_path = unzip_san2(zip_path, data_dir)

    print(f"Filtering nouns from: {extracted_san2_path}")
    kept = filter_noun_lines(extracted_san2_path, output_tsv)
    print(f"Wrote {kept} noun lines to: {output_tsv}")

    # Cleanup intermediates
    zip_path.unlink()
    print(f"Removed: {zip_path}")
    extracted_san2_path.unlink()
    print(f"Removed: {extracted_san2_path}")

    print("Done. Remaining artifact:", output_tsv)


if __name__ == "__main__":
    main()


