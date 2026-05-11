from __future__ import annotations

from pathlib import Path
from urllib.parse import quote_plus


IMAGE_SIZE_QUERY = "q=80&w=900&h=900&auto=format&fit=crop"
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


def unsplash(photo_id: str) -> str:
    return f"https://images.unsplash.com/photo-{photo_id}?{IMAGE_SIZE_QUERY}"


CATEGORY_IMAGE_POOLS = {
    "Fashion": [
        unsplash("1483985988355-763728e1935b"),
        unsplash("1496747611176-843222e1e57c"),
        unsplash("1515886657613-9f3515b0c78f"),
        unsplash("1503342217505-b0a15ec3261c"),
        unsplash("1529139574466-a303027c1d8b"),
    ],
    "Electronics": [
        unsplash("1516321318423-f06f85e504b3"),
        unsplash("1505740420928-5e560c06d30e"),
        unsplash("1517336714731-489689fd1ca8"),
        unsplash("1511707171634-5f897ff02aa9"),
        unsplash("1588508065123-287b28e013da"),
    ],
    "Home & Living": [
        unsplash("1513694203232-719a280e022f"),
        unsplash("1484101403633-562f891dc89a"),
        unsplash("1505693416388-ac5ce068fe85"),
        unsplash("1524758631624-e2822e304c36"),
        unsplash("1505693416388-ac5ce068fe85"),
    ],
    "Skin Care": [
        unsplash("1556228720-195a672e8a03"),
        unsplash("1571781926291-c477ebfd024b"),
        unsplash("1596462502278-27bfdc403348"),
        unsplash("1608248543803-ba4f8c70ae0b"),
        unsplash("1620916566398-39f1143ab7be"),
    ],
    "Footwear": [
        unsplash("1542291026-7eec264c27ff"),
        unsplash("1460353581641-37baddab0fa2"),
        unsplash("1608231387042-66d1773070a5"),
        unsplash("1549298916-b41d501d3772"),
        unsplash("1543508282-6319a3e2621f"),
    ],
    "Watches": [
        unsplash("1523275335684-37898b6baf30"),
        unsplash("1434056886845-dac89ffe9b56"),
        unsplash("1524592094714-0f0654e20314"),
        unsplash("1508057198894-247b23fe5ade"),
        unsplash("1523170335258-f5ed11844a49"),
    ],
    "Grocery": [
        unsplash("1542838132-92c53300491e"),
        unsplash("1518843875459-f738682238a6"),
        unsplash("1506617420156-8e4536971650"),
        unsplash("1610348725531-843dff563e2c"),
        unsplash("1543362906-acfc16c67564"),
    ],
    "Accessories": [
        unsplash("1590874103328-eac38a683ce7"),
        unsplash("1572635196237-14b3f281503f"),
        unsplash("1523779105320-d1cd346ff52b"),
        unsplash("1515562141207-7a88fb7ce338"),
        unsplash("1584917865442-de89df76afd3"),
    ],
    "Sports": [
        unsplash("1517649763962-0c623066013b"),
        unsplash("1599058917212-d750089bc07e"),
        unsplash("1518611012118-696072aa579a"),
        unsplash("1571019613454-1cb2f99b2d8b"),
        unsplash("1517836357463-d25dfeac3438"),
    ],
    "Kids Wear": [
        unsplash("1503919545889-aef636e10ad4"),
        unsplash("1519238263530-99bdd11df2ea"),
        unsplash("1503454537195-1dcabb73ffb9"),
        unsplash("1522771930-78848d9293e8"),
        unsplash("1514090458221-65bb69cf63e6"),
    ],
}


SUBCATEGORY_IMAGE_POOLS = {
    "Western Wear": CATEGORY_IMAGE_POOLS["Fashion"],
    "Ethnic Wear": [unsplash("1610030469983-98e550d6193c"), unsplash("1496747611176-843222e1e57c"), unsplash("1529139574466-a303027c1d8b")],
    "Denim": [unsplash("1594633312681-425c7b97ccd1"), unsplash("1515886657613-9f3515b0c78f"), unsplash("1541099649105-f69ad21f3246")],
    "Activewear": [unsplash("1518611012118-696072aa579a"), unsplash("1517836357463-d25dfeac3438"), unsplash("1518310383802-640c2de311b2")],
    "Audio": [unsplash("1505740420928-5e560c06d30e"), unsplash("1546435770-a3e426bf472b"), unsplash("1484704849700-f032a568e944")],
    "Mobiles": [unsplash("1511707171634-5f897ff02aa9"), unsplash("1516321497487-e288fb19713f"), unsplash("1580910051074-3eb694886505")],
    "Computer Accessories": [unsplash("1517336714731-489689fd1ca8"), unsplash("1587829741301-dc798b83add3"), unsplash("1588508065123-287b28e013da")],
    "Smart Home": [unsplash("1513506003901-1e6a229e2d15"), unsplash("1558002038-1055907df827"), unsplash("1494438639946-1ebd1d20bf85")],
    "Serums": [unsplash("1556228720-195a672e8a03"), unsplash("1571781926291-c477ebfd024b"), unsplash("1620916566398-39f1143ab7be")],
    "Moisturizers": [unsplash("1608248543803-ba4f8c70ae0b"), unsplash("1596462502278-27bfdc403348"), unsplash("1556228720-195a672e8a03")],
    "Sun Care": [unsplash("1620916566398-39f1143ab7be"), unsplash("1596462502278-27bfdc403348"), unsplash("1608248543803-ba4f8c70ae0b")],
    "Cleansers": [unsplash("1571781926291-c477ebfd024b"), unsplash("1556228720-195a672e8a03"), unsplash("1596462502278-27bfdc403348")],
    "Sneakers": [unsplash("1542291026-7eec264c27ff"), unsplash("1608231387042-66d1773070a5"), unsplash("1543508282-6319a3e2621f")],
    "Sandals": [unsplash("1460353581641-37baddab0fa2"), unsplash("1549298916-b41d501d3772"), unsplash("1543508282-6319a3e2621f")],
    "Formal Shoes": [unsplash("1549298916-b41d501d3772"), unsplash("1543508282-6319a3e2621f"), unsplash("1460353581641-37baddab0fa2")],
    "Boots": [unsplash("1543508282-6319a3e2621f"), unsplash("1608231387042-66d1773070a5"), unsplash("1549298916-b41d501d3772")],
}


LEGACY_CATEGORY_ALIASES = {
    "Outerwear": "Fashion",
    "Dresses": "Fashion",
    "Workwear": "Fashion",
    "Festive": "Fashion",
    "Layering": "Fashion",
    "Activewear": "Fashion",
    "Resortwear": "Fashion",
    "Jewellery": "Accessories",
    "Bottomwear": "Fashion",
    "Knitwear": "Fashion",
}


FALLBACK_IMAGE = CATEGORY_IMAGE_POOLS["Fashion"][0]
BROKEN_IMAGE_MARKERS = (
    "source.unsplash.com",
    "placeholder",
    "placehold.co",
    "via.placeholder",
    "dummyimage",
    "example.com",
    "localhost",
)


def normalized_category(category: str | None) -> str:
    if not category:
        return "Fashion"
    return LEGACY_CATEGORY_ALIASES.get(category, category)


def image_pool(category: str | None, subcategory: str | None = None) -> list[str]:
    if subcategory and subcategory in SUBCATEGORY_IMAGE_POOLS:
        return SUBCATEGORY_IMAGE_POOLS[subcategory]
    return CATEGORY_IMAGE_POOLS.get(normalized_category(category), CATEGORY_IMAGE_POOLS["Fashion"])


def catalog_images(category: str | None, subcategory: str | None, seed: int, count: int = 3) -> list[str]:
    pool = image_pool(category, subcategory)
    start = seed % len(pool)
    return [pool[(start + offset) % len(pool)] for offset in range(count)]


def is_usable_image(image: str | None) -> bool:
    image = (image or "").strip()
    if not image:
        return False
    lowered = image.lower()
    if any(marker in lowered for marker in BROKEN_IMAGE_MARKERS):
        return False
    if lowered.startswith("/static/"):
        local_path = STATIC_DIR / image.removeprefix("/static/").replace("/", "\\")
        return local_path.is_file()
    if lowered.startswith("/"):
        return False
    return lowered.startswith(("http://", "https://"))


def safe_product_image(product) -> str:
    image = (getattr(product, "image", "") or "").strip()
    if is_usable_image(image):
        return image
    return catalog_images(getattr(product, "category", None), getattr(product, "subcategory", None), getattr(product, "id", 0) or 0, 1)[0]


def safe_gallery(product) -> list[str]:
    gallery = []
    raw = getattr(product, "image_gallery", None)
    if raw:
        try:
            import json

            gallery = [url for url in json.loads(raw) if isinstance(url, str) and url.strip()]
        except (TypeError, ValueError):
            gallery = []
    cleaned = [url.strip() for url in gallery if is_usable_image(url)]
    if cleaned:
        return cleaned
    return catalog_images(getattr(product, "category", None), getattr(product, "subcategory", None), getattr(product, "id", 0) or 0, 3)


def fallback_image_for(category: str | None = None, subcategory: str | None = None) -> str:
    return catalog_images(category, subcategory, 0, 1)[0]


def encoded_fallback(category: str | None = None, subcategory: str | None = None) -> str:
    return quote_plus(fallback_image_for(category, subcategory))
