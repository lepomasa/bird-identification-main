import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
CLASSES_CSV = REPO_ROOT / "models" / "bsg_v4" / "classes.csv"
APP_ROOT = REPO_ROOT.parent / "LintuTutka"
ASSETS_BIRDS_DIR = APP_ROOT / "assets" / "birds"
MAP_TS_PATH = APP_ROOT / "birdImages.ts"

ASSETS_BIRDS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "LintuTutkaFieldApp/1.0 (https://github.com/luomus/bird-identification)"}


def fetch_wiki_thumb(scientific_name: str, out_file: Path) -> bool:
    query = urllib.parse.quote(scientific_name.replace(" ", "_"))
    api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
    req = urllib.request.Request(api_url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            thumb_url = data.get("thumbnail", {}).get("source")
            if not thumb_url:
                return False
            img_req = urllib.request.Request(thumb_url, headers=HEADERS)
            with urllib.request.urlopen(img_req, timeout=15) as img_resp:
                out_file.write_bytes(img_resp.read())
            return True
    except Exception:
        return False


def main():
    species_entries = []
    with open(CLASSES_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("noise", "").strip().lower() == "true":
                continue
            sci = row["scientific_name"].strip()
            code = row["species_code"].strip().lower()
            if sci and code:
                species_entries.append((sci, code))

    total = len(species_entries)
    print(f"Haetaan pikkukuvat {total} lintulajille kansioon {ASSETS_BIRDS_DIR}...")

    downloaded = []
    for idx, (sci, code) in enumerate(species_entries, start=1):
        filename = f"{code}.jpg"
        out_path = ASSETS_BIRDS_DIR / filename

        if out_path.exists() and out_path.stat().st_size > 1000:
            downloaded.append((sci, filename))
            continue

        ok = fetch_wiki_thumb(sci, out_path)
        if ok:
            downloaded.append((sci, filename))
            print(f"[{idx}/{total}] OK: {sci} -> {filename}")
        else:
            print(f"[{idx}/{total}] Ohitettu (ei kuvaa): {sci}")
        time.sleep(0.15)

    # Luodaan TypeScript-moduuli, josta sovellus lataa kuvat offline-tilassa
    lines = [
        "// Automaattisesti generoitu tiedosto (fetch_bird_images.py)",
        "import { ImageSourcePropType } from 'react-native';",
        "",
        "export const BIRD_IMAGES: Record<string, ImageSourcePropType> = {",
    ]
    for sci, filename in downloaded:
        lines.append(f'  "{sci}": require("./assets/birds/{filename}"),')
    lines.append("};")
    lines.append("")

    MAP_TS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nValmis! Ladattu {len(downloaded)}/{total} kuvaa ja luotu {MAP_TS_PATH}.")


if __name__ == "__main__":
    main()
