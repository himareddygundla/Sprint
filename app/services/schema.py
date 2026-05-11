from sqlalchemy import text


PRODUCT_SCHEMA_COLUMNS = {
    "subcategory": "VARCHAR(80) DEFAULT 'General'",
    "discount_price": "FLOAT",
    "rating": "FLOAT DEFAULT 4.3",
    "image_gallery": "TEXT",
    "colors": "VARCHAR(120)",
    "delivery_info": "VARCHAR(180) DEFAULT 'Fast delivery in 2-4 days'",
    "specifications": "TEXT",
    "review_summary": "TEXT",
    "popularity": "INTEGER DEFAULT 0",
}


def ensure_sqlite_schema(engine):
    """Apply lightweight SQLite column additions for existing local demo DBs."""
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as connection:
        existing = {
            row[1]
            for row in connection.execute(text("PRAGMA table_info(products)")).fetchall()
        }
        for column, ddl in PRODUCT_SCHEMA_COLUMNS.items():
            if column not in existing:
                connection.execute(text(f"ALTER TABLE products ADD COLUMN {column} {ddl}"))
