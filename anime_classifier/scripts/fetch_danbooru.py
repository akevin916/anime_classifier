import argparse
import pathlib
import time
from typing import Dict, List, Union

import requests
import yaml
from tenacity import retry, stop_after_attempt, wait_exponential

BASE_URL = "https://danbooru.donmai.us/posts.json"


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=1, max=20))
def fetch_page(tags: str, page: int, limit: int) -> List[dict]:
    params = {
        "tags": tags,
        "page": page,
        "limit": limit,
    }
    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=1, max=20))
def download_image(url: str, output_path: pathlib.Path) -> None:
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    output_path.write_bytes(resp.content)


def sanitize_filename(name: str) -> str:
    keep = []
    for ch in name:
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def normalize_queries(value: Union[str, List[str]]) -> List[str]:
    if isinstance(value, str):
        return [value.strip()]
    if isinstance(value, list):
        queries = [str(v).strip() for v in value if str(v).strip()]
        if queries:
            return queries
    raise ValueError("Config value must be a string or non-empty list of strings")


def run(config_path: pathlib.Path, output_dir: pathlib.Path, max_per_character: int) -> None:
    config: Dict[str, Union[str, List[str]]] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    for character, raw_tags in config.items():
        tag_queries = normalize_queries(raw_tags)
        char_dir = output_dir / sanitize_filename(character)
        char_dir.mkdir(parents=True, exist_ok=True)

        downloaded = len(list(char_dir.glob("*")))
        print(f"[INFO] character={character}, tag_candidates={tag_queries}, existing={downloaded}")

        for tags in tag_queries:
            if downloaded >= max_per_character:
                break

            page = 1
            got_any = False
            print(f"[INFO] {character}: trying tags='{tags}'")

            while downloaded < max_per_character:
                posts = fetch_page(tags=tags, page=page, limit=100)
                if page == 1:
                    print(f"[INFO] {character}: page1_hits={len(posts)} for tags='{tags}'")
                if not posts:
                    break

                for post in posts:
                    if downloaded >= max_per_character:
                        break

                    image_url = post.get("file_url")
                    ext = post.get("file_ext", "jpg")
                    post_id = post.get("id")
                    if not image_url or not post_id:
                        continue

                    out = char_dir / f"{post_id}.{ext}"
                    if out.exists():
                        continue

                    try:
                        download_image(image_url, out)
                        downloaded += 1
                        got_any = True
                        if downloaded % 25 == 0:
                            print(f"[INFO] {character}: downloaded={downloaded}")
                        time.sleep(0.2)
                    except Exception as exc:
                        print(f"[WARN] Failed to download {image_url}: {exc}")

                page += 1
                time.sleep(0.5)

            if got_any:
                print(f"[INFO] {character}: fetched data with tags='{tags}'")
            else:
                print(f"[WARN] {character}: no downloadable images for tags='{tags}', trying next candidate")

        print(f"[DONE] {character}: total={downloaded}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch anime images from Danbooru by character tags")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="YAML mapping: character -> danbooru tags")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("data/raw"), help="Output root directory")
    parser.add_argument("--max-per-character", type=int, default=1000, help="Max images per character")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.config, args.output, args.max_per_character)
