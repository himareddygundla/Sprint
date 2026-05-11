from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from uuid import uuid4
import json
from app.auth import hash_password
from app.config import settings
from app.models import Product, User, Order, OrderItem, UserActivity, AuditLog
from app.services.product_images import catalog_images
from app.services.user_management_service import Role, UserRole


PRODUCTS = [
    {
        "sku": "FH-CO-001", "name": "Monsoon Commuter Trench", "category": "Outerwear",
        "description": "Water-resistant lightweight trench with a clean city fit and hidden travel pockets.", "price": 3499,
        "stock": 21, "image": "https://images.unsplash.com/photo-1544022613-e87ca75a784a?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL"
    },
    {
        "sku": "FH-DR-002", "name": "Indigo Block-Print Midi Dress", "category": "Dresses",
        "description": "Breathable cotton midi dress with artisan-inspired indigo print and relaxed sleeves.", "price": 2399,
        "stock": 28, "image": "https://images.unsplash.com/photo-1496747611176-843222e1e57c?q=80&w=800&auto=format&fit=crop", "sizes": "XS,S,M,L,XL"
    },
    {
        "sku": "FH-WK-003", "name": "Graphite Workleisure Co-ord", "category": "Workwear",
        "description": "Soft structured co-ord set designed for office days, travel, and evening plans.", "price": 3299,
        "stock": 17, "image": "https://images.unsplash.com/photo-1487222477894-8943e31ef7b2?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL"
    },
    {
        "sku": "FH-FW-004", "name": "Cushion Cloud Knit Sneakers", "category": "Footwear",
        "description": "Lightweight knit sneakers with cushioned soles for long retail walks and daily wear.", "price": 2799,
        "stock": 34, "image": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?q=80&w=800&auto=format&fit=crop", "sizes": "6,7,8,9,10,11"
    },
    {
        "sku": "FH-FE-005", "name": "Copper Thread Festive Kurta", "category": "Festive",
        "description": "Textured kurta with subtle copper threadwork for celebrations and family events.", "price": 2899,
        "stock": 13, "image": "https://images.unsplash.com/photo-1610030469983-98e550d6193c?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL,XXL"
    },
    {
        "sku": "FH-DE-006", "name": "Olive Utility Denim Shacket", "category": "Layering",
        "description": "Overshirt-style denim layer with utility pockets and a relaxed weekend silhouette.", "price": 2599,
        "stock": 19, "image": "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL"
    },
    {
        "sku": "FH-AT-007", "name": "Sage Flex Training Set", "category": "Activewear",
        "description": "Four-way stretch training top and jogger set built for workouts and airport comfort.", "price": 3199,
        "stock": 24, "image": "https://images.unsplash.com/photo-1518611012118-696072aa579a?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL"
    },
    {
        "sku": "FH-BG-008", "name": "Metro Sling Organizer Bag", "category": "Accessories",
        "description": "Compact crossbody sling with organized compartments for phone, wallet, and earbuds.", "price": 1599,
        "stock": 42, "image": "https://images.unsplash.com/photo-1590874103328-eac38a683ce7?q=80&w=800&auto=format&fit=crop", "sizes": "One Size"
    },
    {
        "sku": "FH-RS-009", "name": "Palm Cove Resort Shirt", "category": "Resortwear",
        "description": "Airy printed resort shirt with a camp collar for vacations and summer weekends.", "price": 1699,
        "stock": 31, "image": "https://images.unsplash.com/photo-1603252109303-2751441dd157?q=80&w=800&auto=format&fit=crop", "sizes": "S,M,L,XL,XXL"
    },
    {
        "sku": "FH-JW-010", "name": "Minimal Gold-Tone Hoop Set", "category": "Jewellery",
        "description": "Three-piece hoop set with polished gold-tone finish for everyday styling.", "price": 899,
        "stock": 55, "image": "https://images.unsplash.com/photo-1515562141207-7a88fb7ce338?q=80&w=800&auto=format&fit=crop", "sizes": "One Size"
    },
    {
        "sku": "FH-BT-011", "name": "Tailored Wide-Leg Trousers", "category": "Bottomwear",
        "description": "High-rise wide-leg trousers with a fluid drape for smart casual and office looks.", "price": 2199,
        "stock": 26, "image": "https://images.unsplash.com/photo-1594633312681-425c7b97ccd1?q=80&w=800&auto=format&fit=crop", "sizes": "26,28,30,32,34,36"
    },
    {
        "sku": "FH-KN-012", "name": "Berry Ribbed Knit Top", "category": "Knitwear",
        "description": "Soft ribbed knit top in a berry tone with a fitted profile for easy layering.", "price": 1299,
        "stock": 37, "image": "https://images.unsplash.com/photo-1503342217505-b0a15ec3261c?q=80&w=800&auto=format&fit=crop", "sizes": "XS,S,M,L"
    }
]


ECOMMERCE_CATEGORY_SETS = {
    "Fashion": {
        "options": "XS,S,M,L,XL,XXL",
        "colors": ["Ivory", "Black", "Indigo", "Sage", "Maroon", "Taupe"],
        "images": ["fashion outfit", "linen shirt", "denim jacket", "summer dress", "tailored blazer"],
        "subcategories": {
            "Western Wear": ["Linen Wrap Top", "Pleated Travel Skirt", "Soft Tailored Blazer", "Ribbed Lounge Tee", "Satin Evening Shirt"],
            "Ethnic Wear": ["Block Print Kurta", "Chanderi Dupatta Set", "Cotton Anarkali", "Embroidered Tunic"],
            "Denim": ["High Rise Straight Jeans", "Cropped Denim Jacket", "Utility Denim Shirt", "Wide Leg Jeans"],
            "Activewear": ["Flex Training Tee", "Studio Joggers", "Seamless Sports Bra", "Zip Training Jacket"],
        },
    },
    "Electronics": {
        "options": "Black,Silver,Blue,Graphite",
        "colors": ["Black", "Silver", "Blue", "Graphite", "White"],
        "images": ["wireless earbuds", "laptop accessory", "smartwatch gadget", "keyboard", "power bank"],
        "subcategories": {
            "Audio": ["Noise-Cut Earbuds", "Bass Wireless Headphones", "Mini Bluetooth Speaker", "Podcast USB Microphone"],
            "Mobiles": ["Compact Power Bank", "MagSafe Charger", "Fast Charging Cable", "Phone Camera Lens Kit"],
            "Computer Accessories": ["USB-C Hub", "Bluetooth Keyboard", "Wireless Mouse", "Laptop Cooling Stand"],
            "Smart Home": ["Smart Desk Lamp", "WiFi Plug", "Security Camera", "Digital Alarm Hub"],
        },
    },
    "Home & Living": {
        "options": "One Size",
        "colors": ["Natural", "White", "Terracotta", "Charcoal", "Forest"],
        "images": ["home decor", "ceramic diffuser", "cotton cushion", "storage basket", "throw blanket"],
        "subcategories": {
            "Decor": ["Cotton Cushion Set", "Minimal Wall Clock", "Handwoven Table Runner", "Framed Botanical Print"],
            "Storage": ["Bamboo Storage Basket", "Foldable Closet Organizer", "Underbed Storage Box", "Kitchen Jar Set"],
            "Bedding": ["Textured Throw Blanket", "Cooling Cotton Bedsheet", "Microfiber Comforter", "Quilted Pillow Pair"],
            "Kitchen": ["Ceramic Dinner Set", "Aroma Coffee Mug Pair", "Wooden Serving Tray", "Glass Spice Rack"],
        },
    },
    "Skin Care": {
        "options": "50ml,100ml,Pack of 2",
        "colors": ["All Skin Types", "Dry Skin", "Oily Skin", "Sensitive Skin"],
        "images": ["skincare serum", "face cream", "sunscreen", "cleanser bottle", "beauty toner"],
        "subcategories": {
            "Serums": ["Vitamin C Serum", "Niacinamide Serum", "Hyaluronic Acid Serum", "Retinol Night Serum"],
            "Moisturizers": ["Hydrating Gel Cream", "Barrier Repair Cream", "Oil-Free Moisturizer", "Ceramide Lotion"],
            "Sun Care": ["Mineral Sunscreen", "Matte SPF Gel", "Tinted Sunscreen", "After Sun Calming Gel"],
            "Cleansers": ["Gentle Face Wash", "Rose Water Toner", "Clay Detox Mask", "Night Repair Mask"],
        },
    },
    "Footwear": {
        "options": "6,7,8,9,10,11",
        "colors": ["Black", "Tan", "White", "Navy", "Olive"],
        "images": ["sneakers", "leather shoes", "running shoes", "sandals", "boots"],
        "subcategories": {
            "Sneakers": ["Urban Runner Sneaker", "Court Classic Sneaker", "Knit Walking Sneaker", "Retro Trainer"],
            "Sandals": ["Cork Comfort Sandal", "Braided Flat Sandal", "Sport Trek Sandal", "Platform Slide"],
            "Formal Shoes": ["Leather Slip-On", "Oxford Lace-Up", "Penny Loafer", "Derby Formal Shoe"],
            "Boots": ["Rainproof Chelsea Boot", "Trail Ankle Boot", "Suede Desert Boot", "Moto Buckle Boot"],
        },
    },
    "Watches": {
        "options": "One Size",
        "colors": ["Silver", "Rose Gold", "Black", "Tan", "Navy"],
        "images": ["wrist watch", "smartwatch", "leather watch", "chronograph watch", "fitness watch"],
        "subcategories": {
            "Analog": ["Classic Mesh Watch", "Minimal Leather Watch", "Rose Dial Watch", "Slim Dress Watch"],
            "Smart Watches": ["Fitness Smartwatch", "Hybrid Tracker Watch", "AMOLED Smartwatch", "GPS Training Watch"],
            "Chronograph": ["Chrono Sport Watch", "Aviation Chronograph", "Diver Chrono Watch", "Tachymeter Watch"],
            "Luxury Inspired": ["Sapphire Steel Watch", "Moonphase Dress Watch", "Skeleton Dial Watch", "Ceramic Bezel Watch"],
        },
    },
    "Accessories": {
        "options": "One Size",
        "colors": ["Black", "Tan", "Blush", "Navy", "Olive"],
        "images": ["sling bag", "sunglasses", "canvas tote", "wallet", "laptop sleeve"],
        "subcategories": {
            "Bags": ["Travel Sling Bag", "Canvas Tote", "Mini Bucket Bag", "Laptop Backpack"],
            "Eyewear": ["Polarized Sunglasses", "Blue Light Glasses", "Aviator Sunglasses", "Round Frame Shades"],
            "Wallets": ["Card Holder", "Zip Around Wallet", "Passport Organizer", "Coin Pouch"],
            "Scarves & Belts": ["Silk Hair Scarf", "Braided Belt", "Reversible Belt", "Printed Stole"],
        },
    },
    "Grocery": {
        "options": "500g,1kg,Pack",
        "colors": ["Pack", "Family Pack", "Organic", "Value Pack"],
        "images": ["grocery food", "basmati rice", "olive oil", "granola", "tea blend"],
        "subcategories": {
            "Staples": ["Organic Basmati Rice", "Whole Wheat Atta", "Toor Dal", "Brown Rice"],
            "Oils & Ghee": ["Cold-Pressed Groundnut Oil", "Extra Virgin Olive Oil", "A2 Cow Ghee", "Coconut Cooking Oil"],
            "Snacks": ["Trail Mix Jar", "Roasted Makhana", "Baked Millet Chips", "Protein Peanut Bar"],
            "Breakfast": ["Masala Tea Blend", "Whole Wheat Pasta", "Breakfast Granola", "Instant Oats"],
        },
    },
    "Sports": {
        "options": "S,M,L,XL",
        "colors": ["Black", "Blue", "Grey", "Neon", "Red"],
        "images": ["sports gear", "yoga mat", "training tshirt", "running bottle", "resistance bands"],
        "subcategories": {
            "Fitness Apparel": ["Quick-Dry Training Tee", "Compression Shorts", "Breathable Track Pants", "Training Hoodie"],
            "Yoga": ["Yoga Mat Pro", "Cork Yoga Block", "Stretch Strap", "Meditation Cushion"],
            "Training Gear": ["Resistance Band Kit", "Adjustable Dumbbell", "Skipping Rope", "Grip Strengthener"],
            "Outdoor": ["Hydration Bottle", "Running Waist Pack", "Cycling Gloves", "Sports Towel"],
        },
    },
    "Kids Wear": {
        "options": "2-3Y,4-5Y,6-7Y,8-9Y",
        "colors": ["Yellow", "Blue", "Pink", "Mint", "Red"],
        "images": ["kids clothing", "children tshirt", "kids dress", "school hoodie", "baby clothes"],
        "subcategories": {
            "Boys": ["Dino Print Tee", "School Hoodie", "Cargo Shorts", "Graphic Sweatshirt"],
            "Girls": ["Party Tulle Dress", "Floral Cotton Frock", "Rainbow Fleece Set", "Ruffle Top"],
            "Infants": ["Cotton Sleep Suit", "Soft Romper Pack", "Baby Bodysuit", "Snap Button Sleepsuit"],
            "Schoolwear": ["Soft Denim Dungaree", "Polo Uniform Tee", "Track Pants", "Rain Jacket"],
        },
    },
}


def build_extended_catalog() -> list[dict]:
    generated = []
    adjectives = ["Core", "Premium", "Lite", "Studio", "Travel", "Everyday", "Signature", "Urban", "Classic", "Eco"]
    delivery_windows = ["Delivery by tomorrow in metro cities", "Fast delivery in 2-4 days", "Standard delivery in 3-5 days", "Express shipping available"]
    for category_index, (category, details) in enumerate(ECOMMERCE_CATEGORY_SETS.items(), start=1):
        subcategory_names = list(details["subcategories"].keys())
        for item_index in range(1, 61):
            subcategory = subcategory_names[(item_index - 1) % len(subcategory_names)]
            items = details["subcategories"][subcategory]
            base_name = items[(item_index - 1) % len(items)]
            variant = adjectives[(item_index + category_index) % len(adjectives)]
            color = details["colors"][(item_index + category_index) % len(details["colors"])]
            price = 349 + category_index * 175 + item_index * 43
            discount = round(price * (0.78 + ((item_index % 5) * 0.03)), 2)
            rating = round(4.0 + ((category_index + item_index) % 10) / 10, 1)
            gallery = catalog_images(category, subcategory, item_index + category_index, 3)
            image = gallery[0]
            specs = {
                "Brand": f"SmartRetail {category.split()[0]}",
                "Subcategory": subcategory,
                "Material": "Premium tested materials" if category not in {"Grocery", "Electronics", "Skin Care"} else "Quality certified ingredients/components",
                "Warranty": "7 day replacement" if category == "Grocery" else "6 month service support",
                "Care": "Store in a cool, dry place" if category in {"Grocery", "Skin Care"} else "Follow label instructions",
            }
            reviews = [
                {"name": "Aarav", "rating": rating, "comment": "Looks premium and arrived well packed."},
                {"name": "Meera", "rating": max(4.0, rating - 0.2), "comment": "Good value for the price and useful for daily needs."},
            ]
            generated.append(
                {
                    "sku": f"SRA-{category_index:02d}-{item_index:03d}",
                    "name": f"{variant} {color} {base_name}",
                    "category": category,
                    "subcategory": subcategory,
                    "description": f"{variant} {base_name.lower()} from the {subcategory.lower()} range, selected for {category.lower()} shoppers who want dependable quality, clean styling, and fast fulfillment.",
                    "price": float(price),
                    "discount_price": discount,
                    "rating": rating,
                    "stock": 8 + ((category_index * item_index) % 96),
                    "image": image,
                    "image_gallery": json.dumps(gallery),
                    "sizes": details["options"],
                    "colors": ",".join(details["colors"]),
                    "delivery_info": delivery_windows[(item_index + category_index) % len(delivery_windows)],
                    "specifications": json.dumps(specs),
                    "review_summary": json.dumps(reviews),
                    "popularity": 1000 - item_index * 7 + category_index * 23,
                }
            )
    return generated


PRODUCTS = PRODUCTS + build_extended_catalog()


SAMPLE_USERS = [
    {"name": "John Smith", "email": "john@example.com", "phone": "9876543210", "is_admin": False},
    {"name": "Sarah Johnson", "email": "sarah@example.com", "phone": "8765432109", "is_admin": False},
    {"name": "Mike Davis", "email": "mike@example.com", "phone": "7654321098", "is_admin": False},
    {"name": "Emily Brown", "email": "emily@example.com", "phone": "6543210987", "is_admin": False},
    {"name": "David Wilson", "email": "david@example.com", "phone": "5432109876", "is_admin": False},
    {"name": "Lisa Anderson", "email": "lisa@example.com", "phone": "4321098765", "is_admin": False},
]

ROLES = [
    {"name": "admin", "permissions": '["users.manage", "orders.manage", "products.manage", "analytics.view"]'},
    {"name": "customer", "permissions": '["orders.create", "profile.edit", "cart.manage"]'},
    {"name": "manager", "permissions": '["orders.manage", "products.view", "analytics.view"]'},
]


def sync_product_catalog(db: Session):
    """Keep the demo catalog distinctive even when a local SQLite DB already exists."""
    existing_products = db.query(Product).order_by(Product.id).all()
    products_by_sku = {product.sku: product for product in existing_products}
    used_product_ids = set()
    replace_cursor = 0

    for product_data in PRODUCTS:
        product = products_by_sku.get(product_data["sku"])

        if product is None:
            while replace_cursor < len(existing_products) and existing_products[replace_cursor].id in used_product_ids:
                replace_cursor += 1
            product = existing_products[replace_cursor] if replace_cursor < len(existing_products) else None

        if product is None:
            db.add(Product(**product_data))
            continue

        for field, value in product_data.items():
            setattr(product, field, value)
        used_product_ids.add(product.id)
        replace_cursor += 1

    db.flush()


def seed_data(db: Session):
    # Create admin user
    admin = db.query(User).filter(User.email == settings.admin_email).first()
    if not admin:
        admin = User(
            name="Admin",
            email=settings.admin_email,
            phone="9999999999",
            password_hash=hash_password(settings.admin_password),
            is_admin=True,
        )
        db.add(admin)
        db.flush()

    # Create sample users
    users = []
    for user_data in SAMPLE_USERS:
        existing = db.query(User).filter(User.email == user_data["email"]).first()
        if not existing:
            user = User(
                name=user_data["name"],
                email=user_data["email"],
                phone=user_data["phone"],
                password_hash=hash_password("password123"),
                is_admin=user_data["is_admin"],
                created_at=datetime.utcnow() - timedelta(days=30)
            )
            db.add(user)
            users.append(user)
    db.flush()
    users = db.query(User).filter(User.is_admin == False).all()

    # Create roles
    roles = {}
    for role_data in ROLES:
        existing = db.query(Role).filter(Role.name == role_data["name"]).first()
        if not existing:
            role = Role(name=role_data["name"], permissions=role_data["permissions"])
            db.add(role)
            db.flush()
            roles[role.name] = role

    # Assign roles to users
    if roles:
        for user in users[:3]:
            existing = db.query(UserRole).filter(
                UserRole.user_id == user.id,
                UserRole.role_id == roles.get("customer", db.query(Role).filter(Role.name == "customer").first()).id
            ).first()
            if not existing and roles.get("customer"):
                db.add(UserRole(user_id=user.id, role_id=roles["customer"].id))

    # Create or refresh products
    sync_product_catalog(db)

    products = db.query(Product).all()

    # Create sample orders
    if db.query(Order).count() == 0 and users and products:
        order_statuses = ["Delivered", "Shipped", "Processing", "Pending", "Cancelled"]
        for i, user in enumerate(users):
            for j in range(2, 5):
                product = products[(i + j) % len(products)]
                order = Order(
                    user_id=user.id,
                    order_number=f"ORD-{uuid4().hex[:8].upper()}",
                    customer_name=user.name,
                    phone=user.phone,
                    address=f"Address {j}, Street {i}",
                    city="City",
                    state="State",
                    pincode="000000",
                    status=order_statuses[j % len(order_statuses)],
                    tracking_id=f"TRK-{uuid4().hex[:10].upper()}",
                    total_amount=product.price * j,
                    payment_method="Cash on Delivery",
                    payment_status="Pending",
                    created_at=datetime.utcnow() - timedelta(days=j * 3)
                )
                db.add(order)
                db.flush()
                db.add(
                    OrderItem(
                        order_id=order.id,
                        product_id=product.id,
                        product_name=product.name,
                        size=(product.sizes.split(",")[0] if product.sizes else "M"),
                        quantity=j,
                        unit_price=product.price,
                    )
                )
        db.flush()

    # Create user activity logs
    if db.query(UserActivity).count() == 0 and users:
        activity_types = ["login", "view_product", "add_to_cart", "place_order", "profile_update"]
        for user in users:
            for i in range(5, 15):
                activity = UserActivity(
                    user_id=user.id,
                    activity_type=activity_types[i % len(activity_types)],
                    activity_details=f'{{"action": "{activity_types[i % len(activity_types)]}"}}',
                    page_url="/",
                    ip_address="127.0.0.1",
                    created_at=datetime.utcnow() - timedelta(days=i, hours=i)
                )
                db.add(activity)
        db.flush()

    # Create audit logs
    if db.query(AuditLog).count() == 0:
        audit_actions = [
            ("user_created", "user", "1"),
            ("product_updated", "product", "SH-TS-001"),
            ("order_status_changed", "order", "1"),
            ("login_success", "user", "1"),
            ("password_changed", "user", "1"),
        ]
        for i, (action, entity_type, entity_id) in enumerate(audit_actions * 3):
            audit = AuditLog(
                user_id=1 if admin else None,
                action=action,
                entity_type=entity_type,
                entity_id=entity_id,
                new_values=f'{{"status": "completed", "timestamp": "{datetime.utcnow().isoformat()}"}}',
                ip_address="127.0.0.1",
                created_at=datetime.utcnow() - timedelta(days=i * 2)
            )
            db.add(audit)

    db.commit()
