"""Catalog collection with a fake shop: no network."""

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from omnibarta.catalog import Catalog, Shop, html_to_text, parse_product, save_photo
from tests.conftest import load_script


def png(color=(200, 0, 0)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 10), color).save(buffer, "PNG")
    return buffer.getvalue()


def prices(price, regular=None, currency="BDT"):
    return {"price": str(price), "regular_price": str(regular or price), "currency_code": currency,
            "currency_minor_unit": 2, "price_range": None}  # fmt: skip


def raw(product_id, name, price=125000, **extra):
    data = {
        "id": product_id, "name": name, "permalink": f"https://shop.test/p/{product_id}", "sku": f"S{product_id}",
        "type": "simple", "prices": prices(price, 149900), "is_in_stock": True,
        "stock_availability": {"text": "In stock"}, "categories": [{"name": "Mouse"}], "brands": [],
        "attributes": [], "variations": [], "short_description": "<ul><li>DPI: 12,800</li></ul>",
        "description": "<p>Light &amp; fast</p><script>alert(1)</script>",
        "images": [{"src": f"https://shop.test/img/{product_id}.png"}],
    }  # fmt: skip
    data.update(extra)
    return data


class FakeNet:
    def __init__(self, items, files, variations=None):
        self.items, self.files, self.variations = items, files, variations or {}
        self.requested: list[str] = []

    def __call__(self, url, limit):
        self.requested.append(url)
        if "products?" in url:
            page = int(url.split("&page=")[1].split("&")[0])
            body = [self.items[page - 1]]
            return json.dumps(body).encode(), {"x-wp-totalpages": str(len(self.items))}
        if "/products/" in url:
            return json.dumps(self.variations[int(url.rsplit("/", 1)[1])]).encode(), {}
        if url in self.files:
            return self.files[url], {}
        error = OSError("not found")
        error.code = 404
        raise error


def shop_with(items, files, variations=None):
    net = FakeNet(items, files, variations)
    return Shop("https://shop.test", delay=0, fetch=net), net


def config_file(tmp_path) -> Path:
    path = tmp_path / "config.yaml"
    folders = {name: (tmp_path / name).as_posix() for name in ("data", "reports")}
    path.write_text("paths:\n  data_root: '{data}'\n  reports_root: '{reports}'\n".format(**folders), encoding="utf-8")
    return path


def test_html_becomes_clean_lines():
    assert html_to_text("<ul><li>A &amp; B</li><li>C</li></ul><script>x()</script>") == "A & B\nC"


def test_parse_product_reads_prices_in_taka():
    product = parse_product(raw(1, "EWEADN E7 &#8211; Mouse"), "now")
    assert (product.price_bdt, product.regular_price_bdt) == (1250.0, 1499.0)
    assert product.name == "EWEADN E7 – Mouse" and "alert" not in product.description
    with pytest.raises(ValueError, match="currency"):
        parse_product(raw(2, "x", prices=prices(1, currency="USD")), "now")


def test_only_https_requests_to_the_shop_are_allowed():
    shop, net = shop_with([], {})
    for url in ("http://shop.test/a", "https://evil.test/a", "file:///etc/passwd", "https://shop.test.evil.com/x"):
        with pytest.raises(ValueError):
            shop.get(url)
    assert net.requested == []
    with pytest.raises(ValueError):
        Shop("http://shop.test")


def test_a_cut_off_reply_is_retried(monkeypatch):
    import http.client
    import urllib.request

    calls = []

    class Reply:
        headers = {"X-WP-TotalPages": "1"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def geturl(self):
            return "https://shop.test/a"

        def read(self, size):
            calls.append(size)
            if len(calls) < 3:
                raise http.client.IncompleteRead(b"")
            return b"ok"

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: Reply())
    assert Shop("https://shop.test", delay=0).get("https://shop.test/a")[0] == b"ok" and len(calls) == 3


def test_photos_are_checked_and_named_safely(tmp_path):
    photo = save_photo(png(), "https://shop.test/..%2F..%2Fevil.png", 7, tmp_path)
    assert photo.file.startswith("photos/7/") and (tmp_path / photo.file).is_file()
    assert (photo.width, photo.height) == (20, 10)
    for bad in (b"<html>not an image</html>", b"\x89PNG\r\n\x1a\nbroken"):
        with pytest.raises(ValueError):
            save_photo(bad, "u", 7, tmp_path)


def test_script_builds_the_catalog_and_resumes(tmp_path):
    script = load_script("get_products")
    variation = {"prices": prices(135000), "is_in_stock": False, "images": [{"src": "https://shop.test/img/black.png"}]}
    items = [
        raw(1, "Fantech Sven MP80 Mouse Pad", 55000),
        raw(2, "EWEADN E7 Gaming Mouse", variations=[{"id": 20, "attributes": [{"name": "Colour", "value": "Black"}]}],
            images=[{"src": "https://shop.test/img/2.png"}, {"src": "https://shop.test/img/missing.png"},
                    {"src": "https://elsewhere.test/x.png"}]),
    ]  # fmt: skip
    files = {f"https://shop.test/img/{n}.png": png((i * 40, 0, 0)) for i, n in enumerate(("1", "2", "black"))}
    shop, net = shop_with(items, files, {20: variation})
    arguments = ["--config", str(config_file(tmp_path)), "--output", str(tmp_path / "catalog")]
    assert script.main(arguments, shop=shop) == 0

    catalog = Catalog(tmp_path / "catalog" / "catalog.db")
    mouse = catalog.get(2)
    assert mouse.variations[0].price_bdt == 1350.0 and mouse.variations[0].in_stock is False
    assert len(mouse.photos) == 2  # its own photo and the black variation; bad links are reported
    assert catalog.search_by_name("sven mp80")[0][0].product_id == 1
    assert catalog.search_by_name("zzzz unrelated") == []
    assert not any("elsewhere" in url for url in net.requested)
    report = (tmp_path / "reports" / "catalog.md").read_text(encoding="utf-8")
    assert "Problems (2)" in report

    net.requested.clear()
    assert script.main(arguments, shop=shop) == 0  # saved photos are not downloaded again
    assert "https://shop.test/img/1.png" not in net.requested


def test_empty_shop_keeps_the_old_catalog(tmp_path):
    script = load_script("get_products")
    catalog = Catalog(tmp_path / "catalog" / "catalog.db")
    catalog.save([parse_product(raw(1, "Old"), "then")])
    shop = Shop("https://shop.test", delay=0, fetch=lambda url, limit: (b"[]", {}))
    code = script.main(["--config", str(config_file(tmp_path)), "--output", str(tmp_path / "catalog")], shop=shop)
    assert code == 1 and catalog.get(1).name == "Old"
