from __future__ import annotations

import json
import re
from math import ceil
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.models import Product
from app.services.product_images import safe_gallery, safe_product_image


ALLOWED_SORTS = {"latest", "price_asc", "price_desc", "rating", "popular"}


def category_slug(category: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (category or "").strip().lower())
    return slug.strip("-") or "category"


def category_links(categories: list[str]) -> list[dict]:
    return [{"name": category, "slug": category_slug(category)} for category in categories if category]


def category_from_slug(db: Session, slug: str) -> str | None:
    for category in [row[0] for row in db.query(Product.category).distinct().all()]:
        if category_slug(category) == slug:
            return category
    return None


def effective_price(product: Product) -> float:
    return float(product.discount_price or product.price or 0)


def product_rating(product: Product) -> float:
    return float(product.rating or round(4.1 + (product.id % 8) / 10, 1))


def decode_json_field(value, fallback):
    if not value:
        return fallback
    try:
        parsed = json.loads(value)
        return parsed if parsed else fallback
    except (TypeError, ValueError):
        return fallback


def product_to_dict(product: Product) -> dict:
    gallery = safe_gallery(product)
    image = safe_product_image(product)
    if image not in gallery:
        gallery = [image] + gallery
    return {
        "id": product.id,
        "sku": product.sku,
        "name": product.name,
        "category": product.category,
        "subcategory": product.subcategory or "General",
        "description": product.description,
        "price": float(product.price or 0),
        "discount_price": product.discount_price,
        "effective_price": effective_price(product),
        "rating": product_rating(product),
        "stock": int(product.stock or 0),
        "image": image,
        "thumbnail": image,
        "images": gallery,
        "image_gallery": gallery,
        "sizes": product.sizes or "One Size",
        "colors": product.colors or "",
        "delivery_info": product.delivery_info or "Fast delivery in 2-4 days",
        "specifications": decode_json_field(product.specifications, {}),
        "reviews": decode_json_field(product.review_summary, []),
        "popularity": int(product.popularity or 0),
        "created_at": product.created_at.isoformat() if product.created_at else None,
    }


def build_product_query(
    db: Session,
    q: str = "",
    category: str = "",
    min_price: float | None = None,
    max_price: float | None = None,
    min_rating: float | None = None,
    sort: str = "latest",
):
    query = db.query(Product)
    if category:
        query = query.filter(Product.category == category)
    if q:
        terms = [term for term in q.replace("-", " ").split() if term]
        for term in terms:
            like = f"%{term}%"
            query = query.filter(
                or_(
                    Product.name.ilike(like),
                    Product.category.ilike(like),
                    Product.subcategory.ilike(like),
                    Product.description.ilike(like),
                    Product.sku.ilike(like),
                    Product.colors.ilike(like),
                )
            )
    if min_price is not None:
        query = query.filter(Product.price >= min_price)
    if max_price is not None:
        query = query.filter(Product.price <= max_price)
    if min_rating is not None:
        query = query.filter(Product.rating >= min_rating)

    sort = sort if sort in ALLOWED_SORTS else "latest"
    if sort == "price_asc":
        query = query.order_by(Product.price.asc(), Product.id.desc())
    elif sort == "price_desc":
        query = query.order_by(Product.price.desc(), Product.id.desc())
    elif sort == "rating":
        query = query.order_by(Product.rating.desc(), Product.popularity.desc(), Product.id.desc())
    elif sort == "popular":
        query = query.order_by(Product.popularity.desc(), Product.stock.desc(), Product.id.desc())
    else:
        query = query.order_by(Product.created_at.desc(), Product.id.desc())
    return query


def paginate(query, page: int = 1, per_page: int = 24) -> dict:
    page = max(int(page or 1), 1)
    per_page = max(1, min(int(per_page or 24), 60))
    total = query.count()
    products = query.offset((page - 1) * per_page).limit(per_page).all()
    return {
        "products": products,
        "page": page,
        "per_page": per_page,
        "total": total,
        "pages": max(ceil(total / per_page), 1),
        "has_next": page * per_page < total,
    }
