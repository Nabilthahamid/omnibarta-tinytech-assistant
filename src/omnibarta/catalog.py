"""Product catalog: collected from the shop's public WooCommerce Store API.

Only public product data and photos are read, slowly, from the shop's own domain. The
catalog is the single source of product facts for the assistant: prices and stock are a
snapshot from ``fetched_at`` and must be refreshed before they are quoted to customers.
"""

from __future__ import annotations

import hashlib
import html
import http.client
import io
import json
import logging
import re
import sqlite3
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz, process, utils

from omnibarta.media import sniff

logger = logging.getLogger(__name__)

USER_AGENT = "omnibarta-catalog-collector/1.0"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_JSON_BYTES = 20 * 1024 * 1024
Fetch = Callable[[str, int], tuple[bytes, dict[str, str]]]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Photo(_Strict):
    file: str  # relative to the catalog folder
    url: str
    sha256: str
    width: int
    height: int


class Variation(_Strict):
    variation_id: int
    attributes: dict[str, str]
    price_bdt: float | None = None
    in_stock: bool | None = None
    photo_urls: list[str] = Field(default_factory=list)


class Product(_Strict):
    product_id: int
    name: str = Field(min_length=1)
    url: str
    sku: str = ""
    type: str = "simple"
    price_bdt: float = Field(ge=0)
    regular_price_bdt: float = Field(ge=0)
    max_price_bdt: float | None = None  # set when variations differ in price
    in_stock: bool
    stock_text: str = ""
    categories: list[str] = Field(default_factory=list)
    brands: list[str] = Field(default_factory=list)
    attributes: dict[str, list[str]] = Field(default_factory=dict)
    variations: list[Variation] = Field(default_factory=list)
    short_description: str = ""
    description: str = ""
    rating: float = 0.0
    reviews: int = 0
    image_urls: list[str] = Field(default_factory=list)
    photos: list[Photo] = Field(default_factory=list)
    fetched_at: str = ""


def html_to_text(value: str) -> str:
    """Readable plain text: list items and paragraphs become lines, scripts are removed."""
    value = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", value or "", flags=re.S | re.I)
    value = re.sub(r"</?(p|br|li|h[1-6]|div|tr|ul|ol|table)[^>]*>", "\n", value, flags=re.I)
    value = html.unescape(re.sub(r"<[^>]+>", " ", value))
    lines = (" ".join(line.split()) for line in value.split("\n"))
    return "\n".join(line for line in lines if line)


def money(prices: dict, key: str) -> float:
    """The Store API gives integers in minor units, e.g. 125000 with unit 2 is 1250.00."""
    return int(prices.get(key) or 0) / 10 ** int(prices.get("currency_minor_unit", 2))


def parse_product(raw: dict, fetched_at: str) -> Product:
    prices = raw["prices"]
    if prices.get("currency_code") != "BDT":
        raise ValueError(f"unexpected currency {prices.get('currency_code')!r}")
    price_range = prices.get("price_range") or {}
    return Product(
        product_id=raw["id"],
        name=html.unescape(raw["name"]).strip(),
        url=raw["permalink"],
        sku=raw.get("sku") or "",
        type=raw.get("type") or "simple",
        price_bdt=money(prices, "price"),
        regular_price_bdt=money(prices, "regular_price"),
        max_price_bdt=int(price_range["max_amount"]) / 10 ** int(prices["currency_minor_unit"])
        if price_range.get("max_amount") else None,
        in_stock=bool(raw["is_in_stock"]),
        stock_text=(raw.get("stock_availability") or {}).get("text", ""),
        categories=[html.unescape(c["name"]) for c in raw.get("categories", [])],
        brands=[html.unescape(b["name"]) for b in raw.get("brands", [])],
        attributes={a["name"]: [html.unescape(t["name"]) for t in a.get("terms", [])] for a in raw.get("attributes", [])},
        variations=[
            Variation(variation_id=v["id"],
                      attributes={a["name"]: str(a["value"]) for a in v.get("attributes", [])})
            for v in raw.get("variations", [])
        ],
        short_description=html_to_text(raw.get("short_description", "")),
        description=html_to_text(raw.get("description", "")),
        rating=float(raw.get("average_rating") or 0),
        reviews=int(raw.get("review_count") or 0),
        image_urls=[i["src"] for i in raw.get("images", [])],
        fetched_at=fetched_at,
    )  # fmt: skip


def _ascii_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=quote(parts.path, safe="/%")))


class Shop:
    """Polite reader limited to one HTTPS host, with a pause between requests."""

    def __init__(self, base_url: str, delay: float = 0.5, fetch: Fetch | None = None) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError("the shop address must start with https://")
        self.base, self.host = base_url.rstrip("/"), parts.hostname
        self.delay, self._fetch = delay, fetch or self._download
        self._last = 0.0

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        return parts.scheme == "https" and parts.hostname == self.host

    def _download(self, url: str, limit: int) -> tuple[bytes, dict[str, str]]:
        request = urllib.request.Request(_ascii_url(url), headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if not self.allowed(response.geturl()):
                    raise ValueError("redirected away from the shop")
                data = response.read(limit + 1)
                headers = {k.lower(): v for k, v in response.headers.items()}
        except http.client.HTTPException as error:  # a reply cut off partway: worth retrying
            raise OSError(f"incomplete reply: {type(error).__name__}") from error
        return data, headers

    def get(self, url: str, limit: int = MAX_JSON_BYTES, attempts: int = 5) -> tuple[bytes, dict[str, str]]:
        if not self.allowed(url):
            raise ValueError(f"refusing to read outside the shop: {url}")
        for attempt in range(1, attempts + 1):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                data, headers = self._fetch(url, limit)
                self._last = time.monotonic()
                break
            except OSError as error:  # network errors and 429/5xx: back off and retry
                self._last = time.monotonic()
                if attempt == attempts or getattr(error, "code", 500) in (401, 403, 404):
                    raise
                time.sleep(self.delay * 4 * attempt)
        if len(data) > limit:
            raise ValueError("response is larger than the limit")
        return data, headers

    def api(self, path: str) -> tuple[object, dict[str, str]]:
        data, headers = self.get(f"{self.base}/wp-json/wc/store/v1/{path}")
        return json.loads(data), headers

    def products(self, page_size: int = 20) -> list[Product]:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        found: dict[int, Product] = {}
        page, pages = 1, 1
        while page <= pages:
            items, headers = self.api(f"products?per_page={page_size}&page={page}&orderby=id&order=asc")
            pages = int(headers.get("x-wp-totalpages", 1))
            for raw in items:
                try:
                    found[raw["id"]] = parse_product(raw, stamp)
                except (KeyError, ValueError) as error:
                    logger.warning("skipping product %s: %s", raw.get("id"), error)
            logger.info("product page %d/%d", page, pages)
            page += 1
        return list(found.values())

    def fill_variations(self, product: Product) -> list[str]:
        """Price, stock and photos of each colour or model. Returns error messages."""
        errors = []
        for variation in product.variations:
            try:
                raw, _ = self.api(f"products/{variation.variation_id}")
                variation.price_bdt = money(raw["prices"], "price")
                variation.in_stock = bool(raw["is_in_stock"])
                variation.photo_urls = [i["src"] for i in raw.get("images", [])]
            except (OSError, KeyError, ValueError) as error:
                errors.append(f"variation {variation.variation_id}: {type(error).__name__}")
        priced = [v.price_bdt for v in product.variations if v.price_bdt]
        if priced and max(priced) != min(priced):
            product.price_bdt, product.max_price_bdt = min(priced), max(priced)
        return errors

    def download_photos(self, product: Product, folder: Path, known: dict[str, Photo]) -> list[str]:
        """Save every product and variation photo once, after checking it is a real image."""
        errors: list[str] = []
        urls = dict.fromkeys([*product.image_urls, *(u for v in product.variations for u in v.photo_urls)])
        product.photos = []
        for url in urls:
            photo = known.get(url)
            if photo is None or not (folder / photo.file).is_file():
                try:
                    data, _ = self.get(url, MAX_IMAGE_BYTES)
                    photo = save_photo(data, url, product.product_id, folder)
                except (OSError, ValueError) as error:
                    errors.append(f"{url}: {type(error).__name__}: {error}")
                    continue
                known[url] = photo
            product.photos.append(photo)
        return errors


def save_photo(data: bytes, url: str, product_id: int, folder: Path) -> Photo:
    """Check the bytes are an accepted image, then store them under a safe name."""
    kind = sniff(data[:64])
    if kind is None or kind.kind != "image":
        raise ValueError("not a JPEG, PNG or WebP image")
    try:
        with Image.open(io.BytesIO(data), formats=[kind.pil_format]) as image:
            image.load()
            width, height = image.size
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("the image cannot be decoded") from error
    digest = hashlib.sha256(data).hexdigest()
    relative = f"photos/{int(product_id)}/{digest[:16]}{kind.suffix}"  # never the remote file name
    target = folder / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return Photo(file=relative, url=url, sha256=digest, width=width, height=height)


class Catalog:
    """SQLite store of products; the assistant reads facts only from here."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, data TEXT NOT NULL)")

    def save(self, products: list[Product]) -> None:
        """Replace the catalog with a new snapshot (removed products disappear)."""
        with self.db:
            self.db.execute("DELETE FROM products")
            self.db.executemany(
                "INSERT INTO products VALUES (?, ?, ?)",
                [(p.product_id, p.name, p.model_dump_json()) for p in products],
            )

    def get(self, product_id: int) -> Product | None:
        row = self.db.execute("SELECT data FROM products WHERE id = ?", (product_id,)).fetchone()
        return Product.model_validate_json(row[0]) if row else None

    def all(self) -> list[Product]:
        return [Product.model_validate_json(r[0]) for r in self.db.execute("SELECT data FROM products ORDER BY id")]

    def search_by_name(self, query: str, limit: int = 5, minimum: float = 60.0) -> list[tuple[Product, float]]:
        """Fuzzy match on product names (English letters only)."""
        names = {r[0]: r[1] for r in self.db.execute("SELECT id, name FROM products")}
        matches = process.extract(
            query, names, scorer=fuzz.WRatio, processor=utils.default_process, limit=limit, score_cutoff=minimum
        )
        return [(self.get(key), float(score)) for _, score, key in matches]

    def close(self) -> None:
        self.db.close()


def summary(products: list[Product]) -> dict:
    """Counts and data-quality gaps to fix on the shop."""
    per_category: dict[str, int] = {}
    for product in products:
        for name in product.categories or ["(none)"]:
            per_category[name] = per_category.get(name, 0) + 1
    photos = [len(p.photos) for p in products]
    return {
        "products": len(products),
        "in_stock": sum(p.in_stock for p in products),
        "photos": sum(photos),
        "products_without_photo": sum(n == 0 for n in photos),
        "products_with_one_photo": sum(n == 1 for n in photos),
        "products_with_five_or_more_photos": sum(n >= 5 for n in photos),
        "products_without_description": sum(not (p.description or p.short_description) for p in products),
        "products_without_brand": sum(not p.brands for p in products),
        "products_without_price": sum(p.price_bdt <= 0 for p in products),
        "variable_products": sum(bool(p.variations) for p in products),
        "per_category": dict(sorted(per_category.items(), key=lambda kv: -kv[1])),
    }
