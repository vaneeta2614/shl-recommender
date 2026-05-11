"""
SHL Catalog Scraper
Fetches all Individual Test Solutions from the SHL product catalog.
Saves to catalog.json for use by the agent.
"""
import json
import re
import time
import logging
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

CATALOG_URL = "https://www.shl.com/products/product-catalog/"
CATALOG_FILE = Path(__file__).parent / "catalog.json"
SEED_FILE = Path(__file__).parent / "catalog_seed.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _parse_table_rows(soup: BeautifulSoup, table_header: str) -> list[dict]:
    """Extract rows from a named table in the catalog page."""
    results = []
    tables = soup.find_all("table")
    for table in tables:
        header = table.find("th")
        if header and table_header.lower() in header.get_text(strip=True).lower():
            for row in table.find_all("tr")[1:]:  # skip header row
                cells = row.find_all("td")
                if not cells:
                    continue
                link = cells[0].find("a")
                if not link:
                    continue
                name = link.get_text(strip=True)
                url = link.get("href", "")
                if url and not url.startswith("http"):
                    url = "https://www.shl.com" + url

                # Remote testing check
                remote = bool(cells[1].find("img")) if len(cells) > 1 else False

                # Adaptive/IRT check
                adaptive = bool(cells[2].find("img")) if len(cells) > 2 else False

                # Test types
                test_types = []
                if len(cells) > 3:
                    for span in cells[3].find_all(text=True):
                        t = span.strip()
                        if t and len(t) <= 2:
                            test_types.append(t)
                    # Also check plain text
                    raw = cells[3].get_text(separator=" ").strip()
                    for code in ["A", "B", "C", "D", "E", "K", "P", "S"]:
                        if re.search(rf"\b{code}\b", raw) and code not in test_types:
                            test_types.append(code)

                if name and url:
                    results.append(
                        {
                            "name": name,
                            "url": url,
                            "test_types": test_types,
                            "remote_testing": remote,
                            "adaptive_irt": adaptive,
                            "description": "",
                        }
                    )
    return results


def scrape_catalog(max_pages: int = 40, delay: float = 0.5) -> list[dict]:
    """
    Scrape all Individual Test Solutions from SHL catalog.
    Returns list of assessment dicts.
    """
    all_items: dict[str, dict] = {}
    session = requests.Session()
    session.headers.update(HEADERS)

    page = 0
    while page < max_pages:
        start = page * 12
        url = f"{CATALOG_URL}?start={start}&type=1"
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning(f"Failed to fetch page start={start}: {e}")
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        rows = _parse_table_rows(soup, "Individual Test Solutions")

        if not rows:
            logger.info(f"No more rows at start={start}, stopping.")
            break

        for item in rows:
            all_items[item["url"]] = item

        logger.info(f"Scraped page {page + 1} (start={start}): {len(rows)} items")

        # Check if there's a next page
        pagination = soup.find("nav", {"aria-label": re.compile("pagination", re.I)})
        if not pagination:
            # Try finding next link another way
            next_links = soup.find_all("a", string=re.compile(r"Next", re.I))
            if not next_links:
                break

        page += 1
        time.sleep(delay)

    result = list(all_items.values())
    logger.info(f"Total scraped: {len(result)} Individual Test Solutions")
    return result


def load_catalog(force_refresh: bool = False) -> list[dict]:
    """
    Load catalog from disk if it exists, otherwise build from seed + scrape.
    Returns list of assessment dicts.
    """
    if not force_refresh and CATALOG_FILE.exists():
        try:
            with open(CATALOG_FILE) as f:
                data = json.load(f)
            if data:
                logger.info(f"Loaded {len(data)} assessments from {CATALOG_FILE}")
                return data
        except Exception as e:
            logger.warning(f"Failed to load catalog from {CATALOG_FILE}: {e}")

    # Start with seed data
    catalog: dict[str, dict] = {}
    if SEED_FILE.exists():
        with open(SEED_FILE) as f:
            seed = json.load(f)
        for item in seed:
            catalog[item["url"]] = item
        logger.info(f"Loaded {len(catalog)} items from seed")

    # Try to scrape for fresh/additional data
    try:
        scraped = scrape_catalog()
        if scraped:
            for item in scraped:
                # Scraper entries override seed only if they have more data
                if item["url"] not in catalog or item.get("test_types"):
                    catalog[item["url"]] = {**catalog.get(item["url"], {}), **item}
            logger.info(f"Merged scraped data: {len(catalog)} total assessments")
    except Exception as e:
        logger.warning(f"Scraping failed, using seed data only: {e}")

    result = sorted(catalog.values(), key=lambda x: x["name"].lower())
    save_catalog(result)
    return result


def save_catalog(catalog: list[dict]) -> None:
    """Save catalog to disk."""
    with open(CATALOG_FILE, "w") as f:
        json.dump(catalog, f, indent=2)
    logger.info(f"Saved {len(catalog)} assessments to {CATALOG_FILE}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    catalog = load_catalog(force_refresh=True)
    print(f"Catalog has {len(catalog)} assessments")
    print("Sample:", catalog[:3])
