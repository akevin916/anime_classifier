import argparse
import os
import pathlib
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional
from urllib.parse import parse_qs, urlparse

import yaml
from dotenv import load_dotenv
from pixivpy3 import AppPixivAPI


def load_env() -> None:
    # Prefer loading .env from project root so the script works from any cwd.
    script_path = pathlib.Path(__file__).resolve()
    project_root = script_path.parents[1]
    root_env = project_root / ".env"
    if root_env.exists():
        load_dotenv(dotenv_path=root_env)
    else:
        load_dotenv()


@dataclass
class FetchOptions:
    max_per_character: int
    search_target: str
    sort: str
    include_r18: bool
    min_bookmarks: int


def sanitize_filename(name: str) -> str:
    keep: List[str] = []
    for ch in name:
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def parse_offset(next_url: Optional[str]) -> Optional[int]:
    if not next_url:
        return None
    query = parse_qs(urlparse(next_url).query)
    values = query.get("offset")
    if not values:
        return None
    try:
        return int(values[0])
    except (TypeError, ValueError):
        return None


def load_tag_config(path: pathlib.Path) -> Dict[str, str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config should be a YAML map of class_name -> search query")

    parsed: Dict[str, str] = {}
    for label, query in data.items():
        if not isinstance(label, str) or not isinstance(query, str):
            raise ValueError("Each config item must be: string label -> string query")
        parsed[label.strip()] = query.strip()

    if not parsed:
        raise ValueError("Config is empty")

    return parsed


def get_image_urls(illust) -> Iterable[str]:
    if getattr(illust, "meta_pages", None):
        for page in illust.meta_pages:
            url = page.image_urls.get("original")
            if url:
                yield url
        return

    if getattr(illust, "meta_single_page", None):
        url = illust.meta_single_page.get("original_image_url")
        if url:
            yield url
            return

    large = getattr(illust, "image_urls", {}).get("large")
    if large:
        yield large


def should_skip_illust(illust, include_r18: bool, min_bookmarks: int) -> bool:
    if not include_r18 and getattr(illust, "x_restrict", 0) > 0:
        return True

    if getattr(illust, "sanity_level", 2) >= 6:
        return True

    bookmarks = int(getattr(illust, "total_bookmarks", 0) or 0)
    if bookmarks < min_bookmarks:
        return True

    return False


def existing_illust_ids(label_dir: pathlib.Path) -> set:
    ids = set()
    for p in label_dir.glob("*"):
        stem = p.stem
        if "_p" in stem:
            stem = stem.split("_p", 1)[0]
        if stem.isdigit():
            ids.add(int(stem))
    return ids


def fetch_one_label(
    api: AppPixivAPI,
    label: str,
    query: str,
    output_root: pathlib.Path,
    options: FetchOptions,
) -> None:
    label_dir = output_root / sanitize_filename(label)
    label_dir.mkdir(parents=True, exist_ok=True)

    existing_ids = existing_illust_ids(label_dir)
    downloaded = len(list(label_dir.glob("*")))
    offset = 0

    print(f"[INFO] label={label} query={query} existing_files={downloaded}")

    while downloaded < options.max_per_character:
        result = api.search_illust(
            word=query,
            search_target=options.search_target,
            sort=options.sort,
            offset=offset,
        )

        illusts = list(getattr(result, "illusts", []) or [])
        if not illusts:
            break

        before_round = downloaded

        for illust in illusts:
            if downloaded >= options.max_per_character:
                break

            illust_id = int(getattr(illust, "id", 0) or 0)
            if illust_id <= 0:
                continue
            if illust_id in existing_ids:
                continue
            if should_skip_illust(illust, options.include_r18, options.min_bookmarks):
                continue

            page_idx = 0
            downloaded_this_illust = 0
            for url in get_image_urls(illust):
                if downloaded >= options.max_per_character:
                    break

                suffix = pathlib.Path(urlparse(url).path).suffix.lower()
                if not suffix:
                    suffix = ".jpg"
                filename = f"{illust_id}_p{page_idx}{suffix}"

                try:
                    api.download(url=url, path=str(label_dir), name=filename)
                    downloaded += 1
                    downloaded_this_illust += 1
                    if downloaded % 25 == 0:
                        print(f"[INFO] {label}: downloaded={downloaded}")
                    time.sleep(0.3)
                except Exception as exc:
                    print(f"[WARN] download failed illust={illust_id} url={url} err={exc}")

                page_idx += 1

            if downloaded_this_illust > 0:
                existing_ids.add(illust_id)

        next_offset = parse_offset(getattr(result, "next_url", None))
        if next_offset is None or next_offset == offset:
            break

        if downloaded == before_round:
            print(f"[INFO] {label}: no new files in this page, continue to next offset={next_offset}")

        offset = next_offset
        time.sleep(0.6)

    print(f"[DONE] label={label} total_files={downloaded}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Pixiv images by tag/query into class folders")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="YAML map: class_name -> pixiv query")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("data/raw"), help="Output root directory")
    parser.add_argument("--max-per-character", type=int, default=300, help="Max files per class")
    parser.add_argument(
        "--search-target",
        type=str,
        default="partial_match_for_tags",
        choices=["partial_match_for_tags", "exact_match_for_tags", "title_and_caption"],
        help="Pixiv search target",
    )
    parser.add_argument("--sort", type=str, default="date_desc", choices=["date_desc", "date_asc", "popular_desc"], help="Sort rule")
    parser.add_argument("--include-r18", action="store_true", help="Include R18 works")
    parser.add_argument("--min-bookmarks", type=int, default=100, help="Filter out low-bookmark works")
    parser.add_argument(
        "--refresh-token",
        type=str,
        default=None,
        help="Pixiv refresh token (or set PIXIV_REFRESH_TOKEN env)",
    )
    return parser.parse_args()


def main() -> None:
    load_env()

    args = parse_args()

    refresh_token = args.refresh_token or os.getenv("PIXIV_REFRESH_TOKEN")
    if not refresh_token:
        raise RuntimeError(
            "Pixiv refresh token is required. "
            "Use --refresh-token, or set PIXIV_REFRESH_TOKEN in system env, "
            "or create project-root .env from .env.example."
        )

    tag_map = load_tag_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)

    api = AppPixivAPI()
    api.auth(refresh_token=refresh_token)

    options = FetchOptions(
        max_per_character=args.max_per_character,
        search_target=args.search_target,
        sort=args.sort,
        include_r18=args.include_r18,
        min_bookmarks=args.min_bookmarks,
    )

    for label, query in tag_map.items():
        fetch_one_label(api, label, query, args.output, options)


if __name__ == "__main__":
    main()
