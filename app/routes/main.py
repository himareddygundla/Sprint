from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4
from jinja2 import Environment, FileSystemLoader, select_autoescape

from fastapi import APIRouter, Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from sqlalchemy import func, case
from sqlalchemy.orm import Session, selectinload

from app.auth import (
    create_access_token,
    create_password_reset_token,
    create_refresh_token,
    create_user_session,
    get_current_user,
    get_user_analytics,
    get_user_sessions,
    hash_password,
    log_user_activity,
    mark_password_reset_token_used,
    revoke_all_sessions,
    revoke_refresh_token,
    revoke_session,
    verify_password,
    verify_password_reset_token,
    verify_refresh_token,
)
from app.config import settings
from app.database import get_db
from app.models import CartItem, Order, OrderItem, Product, SupportTicket, User, WishlistItem, AdminDocument, UserActivity, AuditLog, Session as UserSession
from app.services.agent_flow import agent_graph
from app.services.chatbot import chatbot
from app.services.mongo_service import mongo_service
from app.services.rag_service import KB_DIR, rag_service
from app.services.product_search_service import product_search_service
from app.services.product_service import build_product_query, category_from_slug, category_links, paginate, product_to_dict, product_rating, effective_price, decode_json_field
from app.services.product_images import fallback_image_for, safe_gallery, safe_product_image
from app.services.customer_support_agent import customer_support_agent
from app.services.document_search_service import user_document_search_service
from app.services.order_insights_service import order_insights_service
from app.services.customer_segmentation_service import customer_segmentation_service
from app.services.behavior_analysis_service import behavior_analysis_service
from app.services.personalization_service import personalization_service
from app.services.user_alerts_service import user_alerts_service
from app.services.admin_analytics_service import admin_analytics_service
from app.services.demand_forecasting_service import demand_forecasting_service
from app.services.order_forecast_service import order_forecast_service
from app.services.anomaly_detection_service import anomaly_detection_service
from app.services.multi_agent_service import multi_agent_center, InventoryAgent
from app.services.ai_multi_agent_service import ai_multi_agent_center
from app.services.user_management_service import user_management_service
from app.services.admin_settings_service import admin_settings_service
from app.services.azure_management_service import azure_management_service
from app.services.data_engineering_service import data_engineering_service
from app.services.powerbi_service import powerbi_service
from app.email_service import send_password_reset_email
from app.utils import create_payment_reference, create_session_token, generate_order_number, generate_tracking_id

# Initialize logger
logger = logging.getLogger(__name__)

router = APIRouter()

# Create custom Jinja2 environment without caching to avoid "unhashable type: dict" error
env = Environment(
    loader=FileSystemLoader("app/templates"),
    autoescape=select_autoescape(['html', 'xml']),
    auto_reload=False,
    cache_size=0  # Disable caching
)

class CustomJinja2Templates:
    def __init__(self, env):
        self.env = env
    
    def TemplateResponse(self, name, context):
        from fastapi.responses import HTMLResponse
        template = self.env.get_template(name)
        return HTMLResponse(template.render(context))

templates = CustomJinja2Templates(env)

BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "app" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PRODUCT_IMAGE_DIR = BASE_DIR / "app" / "static" / "uploads" / "products"
PRODUCT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

ORDER_TIMELINE = ["Confirmed", "Packed", "Shipped", "Out for Delivery", "Delivered", "Returned"]


def _current_session_id(request: Request) -> str | None:
    token = request.cookies.get("session_token")
    if not token:
        return None
    from app.utils import read_session_token
    payload = read_session_token(token)
    return payload.get("session_id") if payload else None


def _admin_or_redirect(request: Request, db: Session):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return None
    return user


async def _request_payload(request: Request) -> dict:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            return await request.json()
        except Exception:
            return {}
    form = await request.form()
    return dict(form)


def search_visual_matches(db: Session, query: str):
    q = query.lower().replace("-", " ").replace("_", " ")
    tokens = [token for token in q.split() if token]
    products = db.query(Product).all()
    scored = []

    for product in products:
        hay = f"{product.name} {product.category} {product.description}".lower()
        score = sum(2 for t in tokens if t in hay)
        if score:
            scored.append((score, product))

    scored.sort(key=lambda x: (-x[0], x[1].price))
    return [product for _, product in scored[:6]]


def get_recommended_products(db: Session, limit: int = 4):
    return db.query(Product).order_by(Product.stock.desc(), Product.created_at.desc()).limit(limit).all()


def _with_safe_images(products):
    for product in products or []:
        product.image = safe_product_image(product)
    return products


def _product_categories(db: Session) -> list[str]:
    return [row[0] for row in db.query(Product.category).distinct().order_by(Product.category).all() if row[0]]


def _optional_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _timeline_payload(status: str):
    normalized = status if status in ORDER_TIMELINE else "Confirmed"
    active_index = ORDER_TIMELINE.index(normalized)
    return [
        {
            "label": step,
            "done": idx <= active_index,
            "active": idx == active_index,
        }
        for idx, step in enumerate(ORDER_TIMELINE)
    ]


def _cart_items(db: Session, user_id: int):
    return (
        db.query(CartItem, Product)
        .join(Product, CartItem.product_id == Product.id)
        .filter(CartItem.user_id == user_id)
        .all()
    )


def _create_order_from_cart(
    db: Session,
    user: User,
    items: list[tuple[CartItem, Product]],
    customer_name: str,
    phone: str,
    address: str,
    city: str,
    state: str,
    pincode: str,
    payment_method: str,
):
    if not items:
        raise HTTPException(status_code=400, detail="Your cart is empty")

    for cart_item, product in items:
        if product.stock < cart_item.quantity:
            raise HTTPException(status_code=400, detail=f"Insufficient stock for {product.name}")

    payment_method = payment_method if payment_method in {"COD", "Online"} else "COD"
    payment_status = "Paid" if payment_method == "Online" else "Pending"
    payment_reference = create_payment_reference() if payment_method == "Online" else None
    total_amount = sum(cart_item.quantity * effective_price(product) for cart_item, product in items)

    order = Order(
        order_number=generate_order_number(),
        user_id=user.id,
        customer_name=customer_name,
        phone=phone,
        address=address,
        city=city,
        state=state,
        pincode=pincode,
        status="Confirmed",
        tracking_id=generate_tracking_id(),
        total_amount=total_amount,
        payment_method=payment_method,
        payment_status=payment_status,
        payment_reference=payment_reference,
    )
    db.add(order)
    db.flush()

    for cart_item, product in items:
        db.add(
            OrderItem(
                order_id=order.id,
                product_id=product.id,
                product_name=product.name,
                size="Standard",
                quantity=cart_item.quantity,
                unit_price=effective_price(product),
            )
        )
        product.stock -= cart_item.quantity
        db.delete(cart_item)

    db.commit()
    db.refresh(order)
    return order


@router.get("/", response_class=HTMLResponse)
def home(
    request: Request,
    q: str = "",
    category: str = "",
    min_price: str = "",
    max_price: str = "",
    min_rating: str = "",
    sort: str = "latest",
    page: int = 1,
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    min_price_value = _optional_float(min_price)
    max_price_value = _optional_float(max_price)
    min_rating_value = _optional_float(min_rating)
    product_query = build_product_query(db, q, category, min_price_value, max_price_value, min_rating_value, sort)
    page_data = paginate(product_query, page=page, per_page=24)
    products = _with_safe_images(page_data["products"])
    all_products = _with_safe_images(db.query(Product).order_by(Product.stock.desc(), Product.created_at.desc()).limit(40).all())
    categories = _product_categories(db)
    recommended = _with_safe_images(get_recommended_products(db, 8))
    new_arrivals = _with_safe_images(db.query(Product).order_by(Product.created_at.desc(), Product.id.desc()).limit(8).all())
    best_sellers = _with_safe_images(db.query(Product).order_by(Product.stock.desc(), Product.price.desc()).limit(8).all())

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "products": products,
            "all_products": all_products,
            "categories": categories,
            "category_links": category_links(categories),
            "selected_category": category,
            "selected_sort": sort,
            "min_price": min_price_value,
            "max_price": max_price_value,
            "min_rating": min_rating_value,
            "pagination": page_data,
            "visual_query": "",
            "visual_results": [],
            "search_query": q,
            "semantic_results": [],
            "recommended": recommended,
            "new_arrivals": new_arrivals,
            "best_sellers": best_sellers,
            "fallback_image": fallback_image_for(),
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/category/{category_slug}", response_class=HTMLResponse)
def category_products(
    request: Request,
    category_slug: str,
    q: str = "",
    min_price: str = "",
    max_price: str = "",
    min_rating: str = "",
    sort: str = "latest",
    page: int = 1,
    db: Session = Depends(get_db),
):
    category = category_from_slug(db, category_slug)
    if not category:
        raise HTTPException(status_code=404, detail="Category not found")

    user = get_current_user(request, db)
    min_price_value = _optional_float(min_price)
    max_price_value = _optional_float(max_price)
    min_rating_value = _optional_float(min_rating)
    product_query = build_product_query(db, q, category, min_price_value, max_price_value, min_rating_value, sort)
    page_data = paginate(product_query, page=page, per_page=24)
    products = _with_safe_images(page_data["products"])
    categories = _product_categories(db)
    recommended = _with_safe_images(
        db.query(Product)
        .filter(Product.category == category)
        .order_by(Product.popularity.desc(), Product.stock.desc(), Product.id.desc())
        .limit(8)
        .all()
    )

    return templates.TemplateResponse(
        "category.html",
        {
            "request": request,
            "products": products,
            "categories": categories,
            "category_links": category_links(categories),
            "selected_category": category,
            "category_slug": category_slug,
            "selected_sort": sort,
            "min_price": min_price_value,
            "max_price": max_price_value,
            "min_rating": min_rating_value,
            "pagination": page_data,
            "search_query": q,
            "recommended": recommended,
            "fallback_image": fallback_image_for(category),
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/api/products/search")
def product_text_search(
    q: str = "",
    category: str = "",
    min_price: str = "",
    max_price: str = "",
    min_rating: str = "",
    sort: str = "popular",
    page: int = 1,
    limit: int = 12,
    db: Session = Depends(get_db),
):
    query = build_product_query(db, q, category, _optional_float(min_price), _optional_float(max_price), _optional_float(min_rating), sort)
    page_data = paginate(query, page=page, per_page=min(limit, 60))
    products = page_data["products"]
    return JSONResponse({
        "products": [product_to_dict(product) for product in products],
        "total": page_data["total"],
        "page": page_data["page"],
        "has_next": page_data["has_next"],
    })


@router.post("/visual-search/upload", response_class=HTMLResponse)
async def visual_search_upload(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    user = get_current_user(request, db)

    raw_name = (file.filename or "upload").lower()
    safe_name = raw_name.replace(" ", "_")
    save_path = UPLOAD_DIR / safe_name

    content = await file.read()
    save_path.write_bytes(content)

    visual_query = Path(raw_name).stem.replace("_", " ").replace("-", " ")
    products = _with_safe_images(db.query(Product).order_by(Product.created_at.desc()).all())
    visual_results = search_visual_matches(db, visual_query)
    recommended = get_recommended_products(db, 4)
    categories = _product_categories(db)
    page_data = {
        "products": products,
        "page": 1,
        "per_page": len(products),
        "total": len(products),
        "pages": 1,
        "has_next": False,
    }

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "products": products,
            "all_products": products,
            "categories": categories,
            "category_links": category_links(categories),
            "selected_category": "",
            "selected_sort": "latest",
            "min_price": None,
            "max_price": None,
            "min_rating": None,
            "pagination": page_data,
            "visual_query": visual_query,
            "visual_results": visual_results,
            "search_query": visual_query,
            "semantic_results": [],
            "recommended": _with_safe_images(recommended),
            "new_arrivals": products[:8],
            "best_sellers": products[:8],
            "fallback_image": fallback_image_for(),
            "user": user,
            "uploaded_image": f"/app/uploads/{safe_name}",
            "current_product_id": None,
        },
    )


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(
        "login.html",
        {
            "request": request,
            "error": None,
            "user": None,
            "current_product_id": None,
        },
    )


@router.post("/login")
def login(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == email).first()

    if not user or not verify_password(password, user.password_hash):
        return templates.TemplateResponse(
            "login.html",
            {
                "request": request,
                "error": "Invalid email or password",
                "user": None,
                "current_product_id": None,
            },
        )

    session_id = create_user_session(user.id, request, db)
    refresh_token = create_refresh_token(user.id, db)
    
    token = create_session_token({"user_id": user.id, "is_admin": user.is_admin, "session_id": session_id})
    redirect_url = "/admin" if user.is_admin else "/"
    response = RedirectResponse(url=redirect_url, status_code=302)
    response.set_cookie("session_token", token, httponly=True)
    response.set_cookie("refresh_token", refresh_token, httponly=True, max_age=604800)
    
    log_user_activity(user.id, "login", db, request=request)
    
    return response


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse(
        "register.html",
        {
            "request": request,
            "error": None,
            "user": None,
            "current_product_id": None,
        },
    )


@router.post("/register")
def register(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    phone: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    if db.query(User).filter(User.email == email).first():
        return templates.TemplateResponse(
            "register.html",
            {
                "request": request,
                "error": "Email already exists",
                "user": None,
                "current_product_id": None,
            },
        )

    user = User(
        name=name,
        email=email,
        phone=phone,
        password_hash=hash_password(password),
        is_admin=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    session_id = create_user_session(user.id, request, db)
    refresh_token = create_refresh_token(user.id, db)
    
    token = create_session_token({"user_id": user.id, "is_admin": False, "session_id": session_id})
    response = RedirectResponse(url="/", status_code=302)
    response.set_cookie("session_token", token, httponly=True)
    response.set_cookie("refresh_token", refresh_token, httponly=True, max_age=604800)
    
    log_user_activity(user.id, "register", db, request=request)
    
    return response


@router.get("/logout")
def logout(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if user:
        token = request.cookies.get("session_token")
        if token:
            from app.utils import read_session_token
            payload = read_session_token(token)
            if payload:
                session_id = payload.get("session_id")
                if session_id:
                    revoke_session(session_id, db)
        
        refresh_token = request.cookies.get("refresh_token")
        if refresh_token:
            revoke_refresh_token(refresh_token, db)
        
        log_user_activity(user.id, "logout", db, request=request)
    
    response = RedirectResponse(url="/", status_code=302)
    response.delete_cookie("session_token")
    response.delete_cookie("refresh_token")
    return response


@router.post("/api/refresh-token")
def refresh_token(request: Request, db: Session = Depends(get_db)):
    refresh_token = request.cookies.get("refresh_token")
    if not refresh_token:
        raise HTTPException(status_code=401, detail="Refresh token missing")
    
    user_id = verify_refresh_token(refresh_token, db)
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    
    session_id = create_user_session(user.id, request, db)
    new_refresh_token = create_refresh_token(user.id, db)
    revoke_refresh_token(refresh_token, db)
    
    new_access_token = create_session_token({"user_id": user.id, "is_admin": user.is_admin, "session_id": session_id})
    
    response = JSONResponse({"access_token": new_access_token, "token_type": "bearer"})
    response.set_cookie("session_token", new_access_token, httponly=True)
    response.set_cookie("refresh_token", new_refresh_token, httponly=True, max_age=604800)
    
    log_user_activity(user.id, "token_refresh", db, request=request)
    
    return response


@router.get("/forgot-password", response_class=HTMLResponse)
def forgot_password_page(request: Request):
    return templates.TemplateResponse(
        "forgot_password.html",
        {
            "request": request,
            "error": None,
            "success": None,
            "user": None,
            "current_product_id": None,
        },
    )


@router.post("/forgot-password")
def forgot_password(request: Request, email: str = Form(...), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == email).first()
    
    if user:
        reset_token = create_password_reset_token(user.id, db)
        email_sent = send_password_reset_email(user.email, reset_token, user.name)
        
        if email_sent:
            return templates.TemplateResponse(
                "forgot_password.html",
                {
                    "request": request,
                    "error": None,
                    "success": "Password reset link has been sent to your email",
                    "user": None,
                    "current_product_id": None,
                },
            )
        else:
            return templates.TemplateResponse(
                "forgot_password.html",
                {
                    "request": request,
                    "error": "Failed to send email. Please try again later.",
                    "success": None,
                    "user": None,
                    "current_product_id": None,
                },
            )
    
    return templates.TemplateResponse(
        "forgot_password.html",
        {
            "request": request,
            "error": "If an account with this email exists, a reset link has been sent.",
            "success": None,
            "user": None,
            "current_product_id": None,
        },
    )


@router.get("/reset-password", response_class=HTMLResponse)
def reset_password_page(request: Request, token: str, db: Session = Depends(get_db)):
    user_id = verify_password_reset_token(token, db)
    
    if not user_id:
        return templates.TemplateResponse(
            "reset_password.html",
            {
                "request": request,
                "error": "Invalid or expired reset token",
                "success": None,
                "token": None,
                "user": None,
                "current_product_id": None,
            },
        )
    
    return templates.TemplateResponse(
        "reset_password.html",
        {
            "request": request,
            "error": None,
            "success": None,
            "token": token,
            "user": None,
            "current_product_id": None,
        },
    )


@router.post("/reset-password")
def reset_password(
    request: Request,
    token: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    if new_password != confirm_password:
        return templates.TemplateResponse(
            "reset_password.html",
            {
                "request": request,
                "error": "Passwords do not match",
                "success": None,
                "token": token,
                "user": None,
                "current_product_id": None,
            },
        )
    
    user_id = verify_password_reset_token(token, db)
    if not user_id:
        return templates.TemplateResponse(
            "reset_password.html",
            {
                "request": request,
                "error": "Invalid or expired reset token",
                "success": None,
                "token": None,
                "user": None,
                "current_product_id": None,
            },
        )
    
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return templates.TemplateResponse(
            "reset_password.html",
            {
                "request": request,
                "error": "User not found",
                "success": None,
                "token": None,
                "user": None,
                "current_product_id": None,
            },
        )
    
    user.password_hash = hash_password(new_password)
    mark_password_reset_token_used(token, db)
    
    revoke_all_sessions(user_id, db)
    
    log_user_activity(user_id, "password_reset", db, request=request)
    
    return templates.TemplateResponse(
        "login.html",
        {
            "request": request,
            "error": None,
            "success": "Password has been reset successfully. Please login with your new password.",
            "user": None,
            "current_product_id": None,
        },
    )


@router.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    sessions = get_user_sessions(user.id, db)
    analytics = get_user_analytics(user.id, db)
    
    return templates.TemplateResponse(
        "profile.html",
        {
            "request": request,
            "user": user,
            "sessions": sessions,
            "analytics": analytics,
            "current_product_id": None,
        },
    )


@router.post("/profile/update")
def profile_update(
    request: Request,
    name: str = Form(...),
    phone: str = Form(...),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    user.name = name
    user.phone = phone
    db.commit()
    
    log_user_activity(user.id, "profile_update", db, activity_details="Updated profile information", request=request)
    
    return RedirectResponse(url="/profile", status_code=302)


@router.post("/profile/change-password")
def change_password(
    request: Request,
    current_password: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    if not verify_password(current_password, user.password_hash):
        sessions = get_user_sessions(user.id, db)
        analytics = get_user_analytics(user.id, db)
        return templates.TemplateResponse(
            "profile.html",
            {
                "request": request,
                "user": user,
                "sessions": sessions,
                "analytics": analytics,
                "error": "Current password is incorrect",
                "current_product_id": None,
            },
        )
    
    if new_password != confirm_password:
        sessions = get_user_sessions(user.id, db)
        analytics = get_user_analytics(user.id, db)
        return templates.TemplateResponse(
            "profile.html",
            {
                "request": request,
                "user": user,
                "sessions": sessions,
                "analytics": analytics,
                "error": "New passwords do not match",
                "current_product_id": None,
            },
        )
    
    user.password_hash = hash_password(new_password)
    db.commit()

    revoke_all_sessions(user.id, db, except_session_id=_current_session_id(request))
    
    log_user_activity(user.id, "password_change", db, activity_details="Changed password", request=request)
    
    return RedirectResponse(url="/login", status_code=302)


@router.post("/profile/sessions/revoke/{session_id}")
def revoke_user_session(request: Request, session_id: str, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    session = db.query(UserSession).filter(
        UserSession.session_id == session_id,
        UserSession.user_id == user.id
    ).first()
    
    if session:
        revoke_session(session_id, db)
        log_user_activity(user.id, "session_revoke", db, activity_details=f"Revoked session {session_id}", request=request)
    
    return RedirectResponse(url="/profile", status_code=302)


@router.post("/profile/sessions/revoke-all")
def revoke_all_user_sessions(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    token = request.cookies.get("session_token")
    current_session_id = None
    if token:
        from app.utils import read_session_token
        payload = read_session_token(token)
        if payload:
            current_session_id = payload.get("session_id")
    
    revoked_count = revoke_all_sessions(user.id, db, except_session_id=current_session_id)
    
    log_user_activity(user.id, "sessions_revoke_all", db, activity_details=f"Revoked {revoked_count} sessions", request=request)
    
    return RedirectResponse(url="/profile", status_code=302)


@router.get("/product/{product_id}", response_class=HTMLResponse)
def product_detail(request: Request, product_id: int, db: Session = Depends(get_db)):
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    user = get_current_user(request, db)
    
    # AI-powered similar products
    similar_products = product_search_service.get_similar_products(product_id, n_results=4, db=db)
    if not similar_products:
        similar_products = db.query(Product).filter(Product.category == product.category, Product.id != product.id).limit(4).all()
    
    # AI-powered frequently bought together
    frequently_bought = product_search_service.get_frequently_bought_together(product_id, db, limit=4)
    
    recommendations = similar_products or db.query(Product).filter(Product.id != product_id).limit(4).all()
    product_data = product_to_dict(product)
    product.image = product_data["image"]
    _with_safe_images(recommendations)
    _with_safe_images(similar_products)
    _with_safe_images(frequently_bought)

    return templates.TemplateResponse(
        "product.html",
        {
            "request": request,
            "product": product,
            "product_data": product_data,
            "gallery": product_data["image_gallery"],
            "fallback_image": fallback_image_for(product.category, product.subcategory),
            "specifications": product_data["specifications"],
            "reviews": product_data["reviews"],
            "rating": product_data["rating"],
            "sale_price": product_data["effective_price"],
            "recommendations": recommendations,
            "similar_products": similar_products,
            "frequently_bought": frequently_bought,
            "user": user,
            "current_product_id": product.id,
        },
    )


@router.post("/checkout")
def checkout(
    request: Request,
    product_id: int = Form(...),
    quantity: int = Form(...),
    size: str = Form(...),
    customer_name: str = Form(...),
    phone: str = Form(...),
    address: str = Form(...),
    city: str = Form(...),
    state: str = Form(...),
    pincode: str = Form(...),
    payment_method: str = Form("COD"),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    product = db.query(Product).filter(Product.id == product_id).first()
    if quantity < 1 or not product or product.stock < quantity:
        raise HTTPException(status_code=400, detail="Product unavailable or insufficient stock")

    payment_method = payment_method if payment_method in {"COD", "Online"} else "COD"
    payment_status = "Paid" if payment_method == "Online" else "Pending"
    payment_reference = create_payment_reference() if payment_method == "Online" else None

    order = Order(
        order_number=generate_order_number(),
        user_id=user.id,
        customer_name=customer_name,
        phone=phone,
        address=address,
        city=city,
        state=state,
        pincode=pincode,
        status="Confirmed",
        tracking_id=generate_tracking_id(),
        total_amount=effective_price(product) * quantity,
        payment_method=payment_method,
        payment_status=payment_status,
        payment_reference=payment_reference,
    )
    db.add(order)
    db.flush()

    db.add(
        OrderItem(
            order_id=order.id,
            product_id=product.id,
            product_name=product.name,
            size=size,
            quantity=quantity,
            unit_price=effective_price(product),
        )
    )

    product.stock -= quantity

    existing_cart = db.query(CartItem).filter_by(user_id=user.id, product_id=product.id).first()
    if existing_cart:
        db.delete(existing_cart)

    db.commit()
    return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)


@router.get("/cart", response_class=HTMLResponse)
def cart_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    items = _cart_items(db, user.id)
    _with_safe_images([product for _, product in items])
    total = sum(ci.quantity * effective_price(p) for ci, p in items)

    return templates.TemplateResponse(
        "cart.html",
        {
            "request": request,
            "user": user,
            "items": items,
            "total": total,
            "fallback_image": fallback_image_for(),
            "current_product_id": None,
        },
    )


@router.post("/cart/add/{product_id}")
def cart_add(request: Request, product_id: int, quantity: int = Form(1), db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    quantity = max(1, min(quantity or 1, product.stock or 0))
    if quantity < 1:
        raise HTTPException(status_code=400, detail="Product is out of stock")

    item = db.query(CartItem).filter_by(user_id=user.id, product_id=product_id).first()
    if item:
        item.quantity = min((item.quantity or 0) + quantity, product.stock)
    else:
        db.add(CartItem(user_id=user.id, product_id=product_id, quantity=quantity))

    db.commit()
    return RedirectResponse(url="/cart", status_code=302)


@router.post("/cart/update/{product_id}")
def cart_update(request: Request, product_id: int, quantity: int = Form(...), db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    item = db.query(CartItem).filter_by(user_id=user.id, product_id=product_id).first()
    product = db.query(Product).filter(Product.id == product_id).first()
    if not item or not product:
        raise HTTPException(status_code=404, detail="Cart item not found")

    quantity = max(0, min(quantity, product.stock or 0))
    if quantity == 0:
        db.delete(item)
    else:
        item.quantity = quantity
    db.commit()
    return RedirectResponse(url="/cart", status_code=302)


@router.post("/cart/remove/{product_id}")
def cart_remove(request: Request, product_id: int, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    item = db.query(CartItem).filter_by(user_id=user.id, product_id=product_id).first()
    if item:
        db.delete(item)
        db.commit()

    return RedirectResponse(url="/cart", status_code=302)


@router.post("/cart/checkout")
def cart_checkout(
    request: Request,
    customer_name: str = Form(...),
    phone: str = Form(...),
    address: str = Form(...),
    city: str = Form(...),
    state: str = Form(...),
    pincode: str = Form(...),
    payment_method: str = Form("COD"),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    items = _cart_items(db, user.id)
    order = _create_order_from_cart(
        db=db,
        user=user,
        items=items,
        customer_name=customer_name,
        phone=phone,
        address=address,
        city=city,
        state=state,
        pincode=pincode,
        payment_method=payment_method,
    )
    return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)


@router.get("/wishlist", response_class=HTMLResponse)
def wishlist_page(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    items = (
        db.query(WishlistItem, Product)
        .join(Product, WishlistItem.product_id == Product.id)
        .filter(WishlistItem.user_id == user.id)
        .all()
    )
    _with_safe_images([product for _, product in items])

    return templates.TemplateResponse(
        "wishlist.html",
        {
            "request": request,
            "user": user,
            "items": items,
            "fallback_image": fallback_image_for(),
            "current_product_id": None,
        },
    )


@router.post("/wishlist/add/{product_id}")
def wishlist_add(request: Request, product_id: int, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    item = db.query(WishlistItem).filter_by(user_id=user.id, product_id=product_id).first()
    if not item:
        db.add(WishlistItem(user_id=user.id, product_id=product_id))
        db.commit()

    return RedirectResponse(url="/wishlist", status_code=302)


@router.post("/wishlist/remove/{product_id}")
def wishlist_remove(request: Request, product_id: int, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    item = db.query(WishlistItem).filter_by(user_id=user.id, product_id=product_id).first()
    if item:
        db.delete(item)
        db.commit()

    return RedirectResponse(url="/wishlist", status_code=302)


@router.post("/orders/{order_number}/cancel")
def cancel_order(
    request: Request,
    order_number: str,
    cancel_reason: str = Form("Cancelled by customer"),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.order_number == order_number, Order.user_id == user.id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    if order.status in {"Delivered", "Cancelled"}:
        return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)

    order.status = "Cancelled"
    order.cancel_reason = cancel_reason

    if order.payment_method == "Online" and order.payment_status == "Paid":
        order.payment_status = "Refund Initiated"

    for item in order.items:
        product = db.query(Product).filter(Product.id == item.product_id).first()
        if product:
            product.stock += item.quantity

    db.commit()
    return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)

@router.post("/orders/{order_number}/return")
def return_order(request: Request, order_number: str, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(
        Order.order_number == order_number,
        Order.user_id == user.id
    ).first()

    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    if order.status != "Delivered":
        return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)

    if order.return_status != "Not Requested":
        return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)

    order.return_status = "Return Requested"

    if order.payment_method == "Online" and order.payment_status == "Paid":
        order.payment_status = "Refund Initiated"

    db.commit()
    return RedirectResponse(url=f"/orders/{order.order_number}", status_code=302)

@router.get("/orders", response_class=HTMLResponse)
def orders(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    orders = db.query(Order).filter(Order.user_id == user.id).order_by(Order.created_at.desc()).all()

    return templates.TemplateResponse(
        "orders.html",
        {
            "request": request,
            "orders": orders,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/orders/{order_number}", response_class=HTMLResponse)
def order_detail(request: Request, order_number: str, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.order_number == order_number, Order.user_id == user.id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    return templates.TemplateResponse(
        "order_detail.html",
        {
            "request": request,
            "order": order,
            "user": user,
            "timeline": _timeline_payload("Returned" if getattr(order, "return_status", "") == "Returned" else order.status),
            "current_product_id": None,
        },
    )


@router.get("/orders/{order_number}/invoice.txt")
def invoice_download(request: Request, order_number: str, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.order_number == order_number, Order.user_id == user.id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    lines = [
        "FASHION HUB STORE INVOICE",
        f"Order Number: {order.order_number}",
        f"Tracking ID: {order.tracking_id}",
        f"Customer: {order.customer_name}",
        f"Phone: {order.phone}",
        f"Address: {order.address}, {order.city}, {order.state} - {order.pincode}",
        f"Status: {order.status}",
        f"Payment Method: {order.payment_method}",
        f"Payment Status: {order.payment_status}",
        "",
        "Items:",
    ]

    for item in order.items:
        lines.append(
            f"- {item.product_name} | Size: {item.size} | Qty: {item.quantity} | Amount: ₹{item.unit_price * item.quantity:.0f}"
        )

    lines.extend(["", f"Total Amount: ₹{order.total_amount:.0f}"])

    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": f'attachment; filename="invoice_{order.order_number}.txt"'},
    )


@router.post("/api/chat")
def chat_api(request: Request, payload: dict, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    query = payload.get("message", "")
    history = payload.get("history") or []
    current_product_id = payload.get("current_product_id")

    if agent_graph:
        try:
            agent_graph.invoke({"query": query, "intent": ""})
        except Exception:
            pass

    result = chatbot.answer(
        query,
        db,
        user.email if user else None,
        history,
        current_product_id,
    )
    return JSONResponse(result)


@router.post("/api/raise-ticket")
def raise_ticket_api(request: Request, payload: dict, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    email = user.email if user else payload.get("email") or "guest@stylehub.local"
    message = payload.get("message", "Need support")

    result = customer_support_agent.answer(
        f"raise ticket {message}",
        db,
        email,
        payload.get("history") or [],
        payload.get("current_product_id"),
    )
    return JSONResponse(result)


@router.post("/api/search")
def semantic_search_api(request: Request, payload: dict, db: Session = Depends(get_db)):
    """AI-powered semantic product search API"""
    query = payload.get("query", "")
    n_results = payload.get("n_results", 10)
    
    if not query:
        return JSONResponse({"products": [], "error": "Query is required"})
    
    # Index products if not already indexed
    product_search_service.index_products(db)
    
    # Perform semantic search
    results = product_search_service.semantic_search(query, n_results=n_results, db=db)
    
    # Get full product details
    product_ids = [r["id"] for r in results]
    products = db.query(Product).filter(Product.id.in_(product_ids)).all()
    
    # Add similarity scores
    product_dict = {p.id: p for p in products}
    enhanced_results = []
    for result in results:
        if result["id"] in product_dict:
            product = product_dict[result["id"]]
            product_payload = product_to_dict(product)
            product_payload["similarity_score"] = result["similarity_score"]
            enhanced_results.append(product_payload)
    
    return JSONResponse({"products": enhanced_results})


@router.get("/api/recommendations")
def personalized_recommendations_api(request: Request, db: Session = Depends(get_db)):
    """Get personalized recommendations based on user history"""
    user = get_current_user(request, db)
    
    if not user:
        return JSONResponse({"products": [], "error": "User not authenticated"})
    
    recommendations = product_search_service.get_personalized_recommendations(user.id, db, limit=8)
    
    results = [product_to_dict(product) for product in recommendations]
    
    return JSONResponse({"products": results})


@router.get("/api/similar-products/{product_id}")
def similar_products_api(product_id: int, request: Request, db: Session = Depends(get_db)):
    """Get similar products using AI-powered vector similarity"""
    similar_products = product_search_service.get_similar_products(product_id, n_results=6, db=db)
    
    results = [product_to_dict(product) for product in similar_products]
    
    return JSONResponse({"products": results})


@router.get("/api/frequently-bought-together/{product_id}")
def frequently_bought_together_api(product_id: int, db: Session = Depends(get_db)):
    """Get products frequently bought together with the given product"""
    products = product_search_service.get_frequently_bought_together(product_id, db, limit=4)
    
    results = [product_to_dict(product) for product in products]
    
    return JSONResponse({"products": results})


@router.post("/api/smart-filter")
def smart_filter_api(request: Request, payload: dict, db: Session = Depends(get_db)):
    """Smart filtering combining semantic search with metadata filters"""
    query = payload.get("query", "")
    filters = payload.get("filters", {})
    n_results = payload.get("n_results", 20)
    
    # Index products if not already indexed
    product_search_service.index_products(db)
    
    # Perform smart filter
    results = product_search_service.smart_filter(query, filters, db, n_results=n_results)
    
    # Get full product details
    product_ids = [r["id"] for r in results]
    products = db.query(Product).filter(Product.id.in_(product_ids)).all()
    
    # Add similarity scores
    product_dict = {p.id: p for p in products}
    enhanced_results = []
    for result in results:
        if result["id"] in product_dict:
            product = product_dict[result["id"]]
            product_payload = product_to_dict(product)
            product_payload["similarity_score"] = result["similarity_score"]
            enhanced_results.append(product_payload)
    
    return JSONResponse({"products": enhanced_results})


@router.post("/api/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(...),
    doc_type: str = Form(...),
    db: Session = Depends(get_db)
):
    """Upload and index a PDF document"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Save file
    from app.services.document_search_service import USER_DOCS_DIR
    file_path = USER_DOCS_DIR / file.filename
    content = await file.read()
    file_path.write_bytes(content)
    
    # Index the document
    success = user_document_search_service.upload_and_index_pdf(
        file_path,
        title,
        doc_type,
        {"uploaded_by": user.email, "uploaded_at": datetime.utcnow().isoformat()}
    )
    
    if success:
        return JSONResponse({"success": True, "message": "Document indexed successfully"})
    else:
        return JSONResponse({"success": False, "message": "Failed to index document"})


@router.get("/api/documents/search")
def search_documents(request: Request, query: str, doc_type: str = "all", n_results: int = 5):
    """Search indexed documents"""
    if not query:
        return JSONResponse({"results": [], "error": "Query is required"})
    
    if doc_type == "manual":
        results = user_document_search_service.search_manuals(query, n_results=n_results)
    elif doc_type == "policy":
        results = user_document_search_service.search_policies(query, n_results=n_results)
    else:
        results = user_document_search_service.search_all_documents(query, n_results=n_results)
    
    return JSONResponse({"results": results})


@router.get("/api/documents/list")
def list_documents(request: Request, doc_type: str = "all"):
    """List indexed documents"""
    if doc_type == "manual":
        docs = user_document_search_service.get_indexed_documents("manual")
    elif doc_type == "policy":
        docs = user_document_search_service.get_indexed_documents("policy")
    else:
        docs = (
            user_document_search_service.get_indexed_documents("manual") +
            user_document_search_service.get_indexed_documents("policy")
        )
    
    return JSONResponse({"documents": docs})


@router.get("/api/orders/{order_number}/insights")
def get_order_insights(order_number: str, request: Request, db: Session = Depends(get_db)):
    """Get AI-powered insights for an order"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    order = db.query(Order).filter(
        Order.order_number == order_number,
        Order.user_id == user.id
    ).first()
    
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    insights = order_insights_service.get_order_insights(order, db)
    return JSONResponse(insights)


@router.get("/api/orders/{order_number}/delivery-prediction")
def get_delivery_prediction(order_number: str, request: Request, db: Session = Depends(get_db)):
    """Get delivery prediction for an order"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    order = db.query(Order).filter(
        Order.order_number == order_number,
        Order.user_id == user.id
    ).first()
    
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    estimated_delivery = order_insights_service.predict_delivery_date(order)
    delay_info = order_insights_service.estimate_delay(order)
    
    return JSONResponse({
        "order_number": order.order_number,
        "estimated_delivery": estimated_delivery.isoformat() if estimated_delivery else None,
        "delay_info": delay_info
    })


@router.get("/api/user/analytics")
def api_get_user_analytics(request: Request, db: Session = Depends(get_db)):
    """Get comprehensive user order analytics"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    analytics = order_insights_service.get_user_order_analytics(user.id, db)
    return JSONResponse(analytics)


@router.get("/api/user/notifications")
def get_user_notifications(request: Request, db: Session = Depends(get_db)):
    """Get smart notifications for user's orders"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    notifications = order_insights_service.get_all_user_notifications(user.id, db)
    return JSONResponse({"notifications": notifications})


@router.get("/documents", response_class=HTMLResponse)
def documents_page(request: Request, db: Session = Depends(get_db)):
    """Document search page"""
    user = get_current_user(request, db)
    return templates.TemplateResponse(
        "documents.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/order-analytics", response_class=HTMLResponse)
def order_analytics_page(request: Request, db: Session = Depends(get_db)):
    """Order analytics page"""
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    analytics = order_insights_service.get_user_order_analytics(user.id, db)
    notifications = order_insights_service.get_all_user_notifications(user.id, db)
    
    return templates.TemplateResponse(
        "order_analytics.html",
        {
            "request": request,
            "user": user,
            "analytics": analytics,
            "notifications": notifications,
            "current_product_id": None,
        },
    )


@router.get("/api/personalization")
def get_personalization(request: Request, db: Session = Depends(get_db)):
    """Get personalization data for the user"""
    user = get_current_user(request, db)
    if not user:
        return JSONResponse({"error": "Authentication required"})
    
    personalization = personalization_service.get_personalization_data(user.id, db)
    return JSONResponse(personalization)


@router.get("/api/segment")
def get_user_segment(request: Request, db: Session = Depends(get_db)):
    """Get user's customer segment"""
    user = get_current_user(request, db)
    if not user:
        return JSONResponse({"segment": "guest"})
    
    segment = customer_segmentation_service.segment_customer(user.id, db)
    recommendations = customer_segmentation_service.get_segment_recommendations(segment)
    
    return JSONResponse({
        "segment": segment,
        "recommendations": recommendations
    })


@router.get("/api/behavior")
def get_behavior_analysis(request: Request, db: Session = Depends(get_db)):
    """Get user's shopping behavior analysis"""
    user = get_current_user(request, db)
    if not user:
        return JSONResponse({"error": "Authentication required"})
    
    behavior = behavior_analysis_service.get_personalization_insights(user.id, db)
    return JSONResponse(behavior)


@router.get("/api/alerts")
def get_user_alerts(request: Request, unread_only: bool = False, limit: int = 20, db: Session = Depends(get_db)):
    """Get user's alerts"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    alerts = user_alerts_service.get_user_alerts(user.id, db, unread_only=unread_only, limit=limit)
    return JSONResponse({"alerts": alerts})


@router.post("/api/alerts/{alert_id}/read")
def mark_alert_read(alert_id: int, request: Request, db: Session = Depends(get_db)):
    """Mark an alert as read"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    alert = db.query(UserAlert).filter(UserAlert.id == alert_id, UserAlert.user_id == user.id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    success = user_alerts_service.mark_as_read(alert_id, db)
    return JSONResponse({"success": success})


@router.post("/api/alerts/read-all")
def mark_all_alerts_read(request: Request, db: Session = Depends(get_db)):
    """Mark all alerts as read"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    count = user_alerts_service.mark_all_as_read(user.id, db)
    return JSONResponse({"marked_read": count})


@router.delete("/api/alerts/{alert_id}")
def delete_alert(alert_id: int, request: Request, db: Session = Depends(get_db)):
    """Delete an alert"""
    user = get_current_user(request, db)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    alert = db.query(UserAlert).filter(UserAlert.id == alert_id, UserAlert.user_id == user.id).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    success = user_alerts_service.delete_alert(alert_id, db)
    return JSONResponse({"success": success})


@router.get("/alerts", response_class=HTMLResponse)
def alerts_page(request: Request, db: Session = Depends(get_db)):
    """Alerts page"""
    user = get_current_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    
    alerts = user_alerts_service.get_user_alerts(user.id, db, limit=50)
    
    return templates.TemplateResponse(
        "alerts.html",
        {
            "request": request,
            "user": user,
            "alerts": alerts,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/analytics")
def get_admin_analytics(request: Request, db: Session = Depends(get_db)):
    """Get comprehensive admin analytics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    analytics = admin_analytics_service.get_comprehensive_dashboard(db)
    return JSONResponse(analytics)


@router.get("/api/admin/metrics")
def get_admin_metrics(request: Request, db: Session = Depends(get_db)):
    """Get admin dashboard metrics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    metrics = admin_analytics_service.get_dashboard_metrics(db)
    return JSONResponse(metrics)


@router.get("/api/admin/anomaly-alerts")
def get_anomaly_alerts(request: Request, db: Session = Depends(get_db)):
    """Get anomaly alerts"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    alerts = admin_analytics_service.get_anomaly_alerts(db)
    return JSONResponse({"alerts": alerts})


@router.get("/admin/analytics", response_class=HTMLResponse)
def admin_analytics_page(request: Request, db: Session = Depends(get_db)):
    """Admin analytics dashboard page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    analytics = admin_analytics_service.get_comprehensive_dashboard(db)
    
    return templates.TemplateResponse(
        "admin_analytics.html",
        {
            "request": request,
            "user": user,
            "analytics": analytics,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/forecast/train")
def train_forecast_models(request: Request, model_type: str = "all", periods: int = 30, db: Session = Depends(get_db)):
    """Train forecasting models and generate forecasts"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    try:
        forecasts = demand_forecasting_service.train_and_forecast(db, model_type=model_type, periods=periods)
        return JSONResponse(forecasts)
    except Exception as e:
        import traceback
        print(f"Forecast error: {str(e)}")
        print(traceback.format_exc())
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/api/admin/forecast/seasonal")
def get_seasonal_forecast(request: Request, db: Session = Depends(get_db)):
    """Get seasonal forecasting insights"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    seasonal = demand_forecasting_service.get_seasonal_forecast(db)
    return JSONResponse(seasonal)


@router.get("/api/orders/forecast-data")
def get_orders_forecast_data(request: Request, db: Session = Depends(get_db)):
    """Return daily order and revenue history from application orders."""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    try:
        return JSONResponse(order_forecast_service.get_order_forecast_data(db))
    except Exception:
        logger.exception("Failed to load order forecast data")
        raise HTTPException(status_code=500, detail="Unable to load forecast data")


@router.get("/api/orders/forecast")
def get_orders_forecast(request: Request, days: int = 14, db: Session = Depends(get_db)):
    """Build a simple forecast from real order history."""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    try:
        history = order_forecast_service.get_order_forecast_data(db)
        return JSONResponse(order_forecast_service.build_forecast(history, days=max(1, min(days, 30))))
    except Exception:
        logger.exception("Failed to build order forecast")
        raise HTTPException(status_code=500, detail="Unable to build forecast")


@router.get("/admin/forecast", response_class=HTMLResponse)
def forecast_dashboard(request: Request, db: Session = Depends(get_db)):
    """Forecast dashboard page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "forecast_dashboard.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/admin/forecast/reports", response_class=HTMLResponse)
def forecast_reports(request: Request, db: Session = Depends(get_db)):
    """Forecast reports page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "forecast_reports.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/admin/forecast/metrics", response_class=HTMLResponse)
def forecast_metrics(request: Request, db: Session = Depends(get_db)):
    """Forecast model metrics page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "forecast_metrics.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/forecast/upload-dataset")
async def upload_forecast_dataset(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Upload CSV dataset for forecasting with flexible column mapping"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        import io
        import csv
        
        content = await file.read()
        
        # Try different encodings
        decoded_content = None
        for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
            try:
                decoded_content = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        
        if not decoded_content:
            raise HTTPException(status_code=400, detail="Unable to decode CSV file. Please ensure it's saved in UTF-8 format.")
        
        csv_reader = csv.DictReader(io.StringIO(decoded_content))
        
        if not csv_reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV file has no headers")
        
        # Normalize column names to lowercase
        columns = [col.lower().strip() for col in csv_reader.fieldnames]
        
        # Flexible column mapping
        date_col = None
        revenue_col = None
        orders_col = None
        
        # Try to find date column
        for col in columns:
            if col in ['date', 'datetime', 'time', 'timestamp', 'day']:
                date_col = col
                break
        
        # Try to find revenue column
        for col in columns:
            if col in ['revenue', 'sales', 'amount', 'value', 'price', 'total', 'income']:
                revenue_col = col
                break
        
        # Try to find orders column
        for col in columns:
            if col in ['orders', 'order_count', 'quantity', 'count', 'num_orders']:
                orders_col = col
                break
        
        if not date_col or not revenue_col:
            raise HTTPException(
                status_code=400,
                detail=f"CSV must contain date and revenue columns. Found columns: {', '.join(columns)}. "
                      f"Expected columns like: date, revenue (or: datetime, sales, amount, etc.)"
            )
        
        # Parse CSV data with flexible column mapping
        data = []
        parse_errors = []
        
        for row_num, row in enumerate(csv_reader, start=2):  # Start at 2 (header is row 1)
            try:
                # Normalize row keys to lowercase
                normalized_row = {k.lower().strip(): v for k, v in row.items()}
                
                # Parse date with multiple formats
                date_str = normalized_row.get(date_col, '').strip()
                if not date_str:
                    parse_errors.append(f"Row {row_num}: Missing date value")
                    continue
                
                parsed_date = None
                for date_format in ['%Y-%m-%d', '%Y/%m/%d', '%d-%m-%Y', '%d/%m/%Y', '%m/%d/%Y', '%Y%m%d']:
                    try:
                        parsed_date = datetime.strptime(date_str, date_format)
                        break
                    except ValueError:
                        continue
                
                if not parsed_date:
                    parse_errors.append(f"Row {row_num}: Invalid date format '{date_str}'")
                    continue
                
                # Parse revenue
                revenue_str = normalized_row.get(revenue_col, '').strip()
                if not revenue_str:
                    parse_errors.append(f"Row {row_num}: Missing revenue value")
                    continue
                
                # Remove currency symbols and commas
                revenue_str = revenue_str.replace('$', '').replace('€', '').replace('£', '').replace(',', '').strip()
                
                try:
                    revenue = float(revenue_str)
                except ValueError:
                    parse_errors.append(f"Row {row_num}: Invalid revenue value '{revenue_str}'")
                    continue
                
                if revenue < 0:
                    parse_errors.append(f"Row {row_num}: Revenue cannot be negative")
                    continue
                
                # Parse orders (optional)
                orders = 1
                if orders_col:
                    orders_str = normalized_row.get(orders_col, '1').strip()
                    try:
                        orders = int(orders_str)
                    except ValueError:
                        orders = 1
                
                data.append({
                    'date': parsed_date,
                    'revenue': revenue,
                    'orders': orders
                })
            except Exception as e:
                parse_errors.append(f"Row {row_num}: {str(e)}")
                continue
        
        if not data:
            error_msg = "No valid data found in CSV"
            if parse_errors:
                error_msg += f". First few errors: {parse_errors[:5]}"
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Sort by date
        data.sort(key=lambda x: x['date'])
        
        # Check for duplicate dates and aggregate
        date_dict = {}
        for item in data:
            date_str = item['date'].strftime('%Y-%m-%d')
            if date_str in date_dict:
                date_dict[date_str]['revenue'] += item['revenue']
                date_dict[date_str]['orders'] += item['orders']
            else:
                date_dict[date_str] = {
                    'date': date_str,
                    'revenue': item['revenue'],
                    'orders': item['orders']
                }
        
        # Convert back to list
        data = list(date_dict.values())
        data.sort(key=lambda x: x['date'])
        
        # Return response with warnings if there were parse errors
        response_data = {
            "success": True,
            "message": f"Successfully loaded {len(data)} records",
            "data": data,
            "record_count": len(data),
            "columns_found": {
                "date": date_col,
                "revenue": revenue_col,
                "orders": orders_col
            }
        }
        
        if parse_errors:
            response_data["warnings"] = f"Some rows had errors and were skipped: {len(parse_errors)} errors"
            response_data["sample_errors"] = parse_errors[:3]
        
        return JSONResponse(response_data)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_detail = f"Error processing CSV: {str(e)}"
        logger.error(f"CSV upload error: {str(e)}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=error_detail)

@router.post("/api/admin/forecast/with-custom-data")
def forecast_with_custom_data(
    request: Request,
    body: Dict = Body(...),
    db: Session = Depends(get_db)
):
    """Generate forecast using custom uploaded data"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    try:
        # Parse date strings to datetime objects
        raw_data = body.get('data', [])
        model_type = body.get('model_type', 'all')
        periods = body.get('periods', 30)
        
        parsed_data = []
        for item in raw_data:
            try:
                parsed_data.append({
                    'date': datetime.strptime(item['date'], '%Y-%m-%d'),
                    'revenue': float(item['revenue']),
                    'orders': int(item.get('orders', 1))
                })
            except (ValueError, KeyError) as e:
                print(f"Error parsing row: {item}, error: {e}")
                continue
        
        if not parsed_data:
            raise HTTPException(status_code=400, detail="No valid data after parsing")
        
        result = demand_forecasting_service.train_and_forecast(
            db=db,
            model_type=model_type,
            periods=periods,
            custom_data=parsed_data
        )
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        print(f"Forecast error: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


@router.get("/api/admin/anomaly/detect")
def detect_anomalies(request: Request, db: Session = Depends(get_db)):
    """Detect anomalies using ML models"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    report = anomaly_detection_service.get_comprehensive_anomaly_report(db)
    return JSONResponse(report)


@router.get("/api/admin/anomaly/heatmap")
def get_anomaly_heatmap(request: Request, db: Session = Depends(get_db)):
    """Get anomaly heatmap data"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    heatmap = anomaly_detection_service.get_anomaly_heatmap_data(db)
    return JSONResponse({"heatmap": heatmap})


@router.get("/api/admin/anomaly/metrics")
def get_fraud_metrics(request: Request, db: Session = Depends(get_db)):
    """Get fraud detection metrics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    metrics = anomaly_detection_service.get_fraud_metrics(db)
    return JSONResponse(metrics)


@router.post("/api/admin/anomaly/{order_id}/mark-fraud")
def mark_order_fraud(order_id: int, request: Request, db: Session = Depends(get_db)):
    """Mark an order as fraudulent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    success = anomaly_detection_service.mark_as_fraud(order_id, db)
    return JSONResponse({"success": success})


@router.get("/admin/anomaly", response_class=HTMLResponse)
def anomaly_dashboard(request: Request, db: Session = Depends(get_db)):
    """Anomaly detection dashboard page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "anomaly_dashboard.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/agents/status")
def get_agents_status(request: Request, db: Session = Depends(get_db)):
    """Get status of all agents"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    status = ai_multi_agent_center.get_agent_status()
    return JSONResponse(status)


@router.post("/api/admin/agents/{agent_name}/execute")
def execute_agent_task(agent_name: str, request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """Execute a task through a specific agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    task_type = payload.get("task_type")
    params = payload.get("params", {})
    
    result = ai_multi_agent_center.execute_task(agent_name, task_type, params, db)
    return JSONResponse(result)


@router.get("/api/admin/agents/tasks")
def get_agent_tasks(request: Request, limit: int = 50, db: Session = Depends(get_db)):
    """Get agent task history"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    tasks = ai_multi_agent_center.get_task_history(limit)
    return JSONResponse({"tasks": tasks})


@router.get("/api/admin/agents/logs")
def get_agent_logs(request: Request, limit: int = 100, db: Session = Depends(get_db)):
    """Get orchestration logs"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    logs = ai_multi_agent_center.get_orchestration_logs(limit)
    return JSONResponse({"logs": logs})


@router.post("/api/admin/agents/{agent_name}/reset")
def reset_agent(agent_name: str, request: Request, db: Session = Depends(get_db)):
    """Reset an agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    success = ai_multi_agent_center.reset_agent(agent_name)
    return JSONResponse({"success": success})


@router.post("/api/admin/agents/tasks/{task_id}/retry")
def retry_agent_task(task_id: str, request: Request, db: Session = Depends(get_db)):
    """Retry a failed agent task."""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    result = ai_multi_agent_center.retry_task(task_id, db)
    return JSONResponse(result)


@router.get("/api/admin/inventory/predict-shortages")
def predict_inventory_shortages(request: Request, days_ahead: int = 14, db: Session = Depends(get_db)):
    """Predict inventory shortages using Stock Sentinel Agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = ai_multi_agent_center.execute_task("inventory", "predict_shortages", {"days_ahead": days_ahead}, db)
    return JSONResponse(result)


@router.get("/api/admin/inventory/recommend-reorder")
def recommend_reorder_quantities(request: Request, product_id: int = None, db: Session = Depends(get_db)):
    """Get reorder recommendations from Stock Sentinel Agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = ai_multi_agent_center.execute_task("inventory", "recommend_reorder", {"product_id": product_id}, db)
    return JSONResponse(result)


@router.get("/api/admin/inventory/anomalies")
def detect_inventory_anomalies(request: Request, db: Session = Depends(get_db)):
    """Detect inventory anomalies using Stock Sentinel Agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = ai_multi_agent_center.execute_task("inventory", "detect_anomalies", {}, db)
    return JSONResponse(result)


@router.get("/api/admin/inventory/warehouse-analytics")
def get_warehouse_analytics(request: Request, db: Session = Depends(get_db)):
    """Get warehouse analytics from Stock Sentinel Agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = ai_multi_agent_center.execute_task("inventory", "warehouse_analytics", {}, db)
    return JSONResponse(result)


@router.get("/admin/agents", response_class=HTMLResponse)
def agents_control_center(request: Request, db: Session = Depends(get_db)):
    """Multi-Agent Control Center page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "agents_control_center.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/agents/communications")
def get_agent_communications(request: Request, limit: int = 50, db: Session = Depends(get_db)):
    """Get inter-agent communications (MCP protocol logs)"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    comms = ai_multi_agent_center.get_agent_communications(limit)
    return JSONResponse({"communications": comms})


@router.post("/api/admin/agents/orchestrate")
def orchestrate_multi_agent(request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """Orchestrate a complex task across multiple agents"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    task_plan = payload.get("task_plan", [])
    if not task_plan:
        raise HTTPException(status_code=400, detail="Task plan required")
    
    result = ai_multi_agent_center.orchestrate_multi_agent_task(task_plan, db)
    return JSONResponse(result)


@router.post("/api/admin/agents/{agent_name}/ai-analysis")
def agent_ai_analysis(agent_name: str, request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """Execute AI-powered analysis task on an agent"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    task_type_mapping = {
        "inventory": "ai_inventory_analysis",
        "retail_analyst": "ai_retail_insights",
        "ml_insights": "ai_ml_analysis",
        "document_intelligence": "semantic_search"
    }
    
    ai_task_type = task_type_mapping.get(agent_name)
    if not ai_task_type:
        raise HTTPException(status_code=400, detail=f"AI analysis not available for agent: {agent_name}")
    
    result = ai_multi_agent_center.execute_task(agent_name, ai_task_type, payload, db)
    return JSONResponse(result)


@router.post("/api/admin/agents/document/answer")
def document_answer_question(request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """Answer question using Knowledge Concierge Agent with RAG"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    question = payload.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Question required")
    
    result = ai_multi_agent_center.execute_task(
        "document_intelligence",
        "answer_question",
        {"question": question},
        db
    )
    return JSONResponse(result)


@router.get("/admin/inventory/ai", response_class=HTMLResponse)
def inventory_ai_dashboard(request: Request, db: Session = Depends(get_db)):
    """AI Inventory Management Dashboard"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "inventory_ai_dashboard.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


# ───────────────────────────────────────────────────────────────────────────────
# STORE MANAGEMENT ROUTES
# ───────────────────────────────────────────────────────────────────────────────

@router.get("/admin/products", response_class=HTMLResponse)
def admin_products(request: Request, db: Session = Depends(get_db)):
    """Products Management Page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get all products
    products = db.query(Product).order_by(Product.created_at.desc()).all()
    
    # Get product statistics
    total_products = len(products)
    low_stock_count = len([p for p in products if p.stock < 10])
    out_of_stock_count = len([p for p in products if p.stock == 0])
    total_value = sum(p.price * p.stock for p in products)
    
    # Get categories
    categories = db.query(Product.category).distinct().all()
    categories = [c[0] for c in categories]
    
    return templates.TemplateResponse(
        "admin_products.html",
        {
            "request": request,
            "user": user,
            "products": products,
            "total_products": total_products,
            "low_stock_count": low_stock_count,
            "out_of_stock_count": out_of_stock_count,
            "total_value": total_value,
            "categories": categories,
            "fallback_image": fallback_image_for(),
            "current_product_id": None,
        },
    )


@router.get("/api/admin/products")
def api_get_products(
    request: Request,
    category: str = None,
    search: str = None,
    stock_status: str = None,
    db: Session = Depends(get_db)
):
    """API to get products with filters"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    query = db.query(Product)
    
    if category:
        query = query.filter(Product.category == category)
    
    if search:
        search = f"%{search}%"
        query = query.filter(
            (Product.name.ilike(search)) | (Product.sku.ilike(search))
        )
    
    if stock_status:
        if stock_status == "low":
            query = query.filter(Product.stock < 10)
        elif stock_status == "out":
            query = query.filter(Product.stock == 0)
        elif stock_status == "in":
            query = query.filter(Product.stock > 0)
    
    products = query.order_by(Product.created_at.desc()).all()
    
    return JSONResponse([product_to_dict(p) for p in products])


@router.get("/api/admin/products/{product_id}")
def api_get_product(product_id: int, request: Request, db: Session = Depends(get_db)):
    """API to get a single product by ID"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    payload = product_to_dict(product)
    payload["specifications_raw"] = product.specifications
    payload["review_summary_raw"] = product.review_summary
    return JSONResponse(payload)


@router.post("/api/admin/products")
def api_create_product(
    request: Request,
    sku: str = Form(...),
    name: str = Form(...),
    category: str = Form(...),
    subcategory: str = Form("General"),
    description: str = Form(""),
    price: float = Form(...),
    discount_price: float = Form(None),
    rating: float = Form(4.3),
    stock: int = Form(...),
    sizes: str = Form("S,M,L,XL"),
    colors: str = Form(""),
    delivery_info: str = Form("Fast delivery in 2-4 days"),
    image_url: str = Form(""),
    image_file: UploadFile = File(None),
    db: Session = Depends(get_db)
):
    """API to create a new product"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    sku = sku.strip()
    name = name.strip()
    category = category.strip()
    if not sku or not name or not category:
        raise HTTPException(status_code=400, detail="SKU, name and category are required")
    if price <= 0 or stock < 0:
        raise HTTPException(status_code=400, detail="Price must be positive and stock cannot be negative")
    if discount_price is not None and discount_price <= 0:
        discount_price = None
    if discount_price is not None and discount_price > price:
        raise HTTPException(status_code=400, detail="Discount price cannot exceed price")
    rating = max(0, min(rating or 4.3, 5))

    existing = db.query(Product).filter(Product.sku == sku).first()
    if existing:
        raise HTTPException(status_code=400, detail="SKU already exists")

    image = image_url.strip() if image_url else ""
    if image_file and image_file.filename:
        safe_name = f"{uuid4().hex}_{Path(image_file.filename).name.replace(' ', '_')}"
        file_path = PRODUCT_IMAGE_DIR / safe_name
        with file_path.open("wb") as handle:
            handle.write(image_file.file.read())
        image = f"/static/uploads/products/{safe_name}"
    if not image:
        image = fallback_image_for(category, subcategory)
    
    product = Product(
        sku=sku,
        name=name,
        category=category,
        subcategory=subcategory or "General",
        description=description or f"{name} from {category}.",
        price=price,
        discount_price=discount_price,
        rating=rating,
        stock=stock,
        sizes=sizes,
        colors=colors,
        delivery_info=delivery_info,
        image=image,
        image_gallery=json.dumps([image]),
        popularity=0,
    )
    db.add(product)
    db.commit()
    db.refresh(product)
    
    return JSONResponse({
        "success": True,
        "message": "Product created successfully",
        "product_id": product.id
    })


@router.put("/api/admin/products/{product_id}")
def api_update_product(
    product_id: int,
    request: Request,
    name: str = Form(None),
    category: str = Form(None),
    subcategory: str = Form(None),
    description: str = Form(None),
    price: float = Form(None),
    discount_price: float = Form(None),
    rating: float = Form(None),
    stock: int = Form(None),
    sizes: str = Form(None),
    colors: str = Form(None),
    delivery_info: str = Form(None),
    image_url: str = Form(None),
    image_file: UploadFile = File(None),
    db: Session = Depends(get_db)
):
    """API to update a product"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    if name:
        product.name = name
    if category:
        product.category = category
    if subcategory:
        product.subcategory = subcategory
    if description:
        product.description = description
    if price is not None:
        if price <= 0:
            raise HTTPException(status_code=400, detail="Price must be positive")
        product.price = price
    if discount_price is not None:
        if discount_price <= 0 or discount_price > product.price:
            raise HTTPException(status_code=400, detail="Discount price must be positive and below price")
        product.discount_price = discount_price
    if rating is not None:
        product.rating = max(0, min(rating, 5))
    if stock is not None:
        if stock < 0:
            raise HTTPException(status_code=400, detail="Stock cannot be negative")
        product.stock = stock
    if sizes:
        product.sizes = sizes
    if colors is not None:
        product.colors = colors
    if delivery_info:
        product.delivery_info = delivery_info
    if image_url:
        product.image = image_url.strip()
    if image_file and image_file.filename:
        safe_name = f"{uuid4().hex}_{Path(image_file.filename).name.replace(' ', '_')}"
        file_path = PRODUCT_IMAGE_DIR / safe_name
        with file_path.open("wb") as handle:
            handle.write(image_file.file.read())
        product.image = f"/static/uploads/products/{safe_name}"
    product.image_gallery = json.dumps([product.image])
    
    db.commit()
    db.refresh(product)
    
    return JSONResponse({
        "success": True,
        "message": "Product updated successfully"
    })


@router.delete("/api/admin/products/{product_id}")
def api_delete_product(product_id: int, request: Request, db: Session = Depends(get_db)):
    """API to delete a product"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    db.delete(product)
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": "Product deleted successfully"
    })


@router.get("/admin/inventory", response_class=HTMLResponse)
def admin_inventory(request: Request, db: Session = Depends(get_db)):
    """Inventory Management Page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get inventory data
    products = db.query(Product).order_by(Product.stock.asc()).all()
    
    # Calculate metrics
    total_products = len(products)
    low_stock = len([p for p in products if 0 < p.stock < 10])
    out_of_stock = len([p for p in products if p.stock == 0])
    healthy_stock = len([p for p in products if p.stock >= 10])
    
    # Calculate inventory value by category
    category_values = {}
    for p in products:
        if p.category not in category_values:
            category_values[p.category] = 0
        category_values[p.category] += p.price * p.stock
    
    return templates.TemplateResponse(
        "admin_inventory.html",
        {
            "request": request,
            "user": user,
            "products": products,
            "total_products": total_products,
            "low_stock": low_stock,
            "out_of_stock": out_of_stock,
            "healthy_stock": healthy_stock,
            "category_values": category_values,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/inventory/update/{product_id}")
def api_update_inventory(
    product_id: int,
    request: Request,
    stock_change: int = Form(...),
    reason: str = Form(""),
    db: Session = Depends(get_db)
):
    """API to update product inventory"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    product = db.query(Product).filter(Product.id == product_id).first()
    if not product:
        raise HTTPException(status_code=404, detail="Product not found")
    
    new_stock = product.stock + stock_change
    if new_stock < 0:
        raise HTTPException(status_code=400, detail="Stock cannot be negative")
    
    product.stock = new_stock
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": "Inventory updated",
        "new_stock": new_stock,
        "product_name": product.name
    })


@router.get("/admin/orders", response_class=HTMLResponse)
def admin_orders(
    request: Request,
    status: str = None,
    date_from: str = None,
    date_to: str = None,
    db: Session = Depends(get_db)
):
    """Orders Management Page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Build query and eager load order items
    query = db.query(Order).options(selectinload(Order.items))
    
    if status:
        query = query.filter(Order.status == status)
    
    if date_from:
        try:
            from datetime import datetime
            from_date = datetime.strptime(date_from, "%Y-%m-%d")
            query = query.filter(Order.created_at >= from_date)
        except:
            pass
    
    if date_to:
        try:
            from datetime import datetime
            to_date = datetime.strptime(date_to, "%Y-%m-%d")
            query = query.filter(Order.created_at <= to_date)
        except:
            pass
    
    orders = query.order_by(Order.created_at.desc()).all()
    
    # Calculate statistics
    total_orders = len(orders)
    total_revenue = sum(o.total_amount for o in orders)
    pending_orders = len([o for o in orders if o.status == "Processing"])
    shipped_orders = len([o for o in orders if o.status == "Shipped"])
    delivered_orders = len([o for o in orders if o.status == "Delivered"])
    cancelled_orders = len([o for o in orders if o.status == "Cancelled"])
    
    return templates.TemplateResponse(
        "admin_orders.html",
        {
            "request": request,
            "user": user,
            "orders": orders,
            "total_orders": total_orders,
            "total_revenue": total_revenue,
            "pending_orders": pending_orders,
            "shipped_orders": shipped_orders,
            "delivered_orders": delivered_orders,
            "cancelled_orders": cancelled_orders,
            "current_filter": status,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/orders/{order_id}")
def api_get_order_details(order_id: int, request: Request, db: Session = Depends(get_db)):
    """API to get order details"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    return JSONResponse({
        "id": order.id,
        "order_number": order.order_number,
        "customer_name": order.customer_name,
        "phone": order.phone,
        "address": order.address,
        "city": order.city,
        "state": order.state,
        "pincode": order.pincode,
        "status": order.status,
        "tracking_id": order.tracking_id,
        "total_amount": order.total_amount,
        "payment_method": order.payment_method,
        "payment_status": order.payment_status,
        "return_status": order.return_status,
        "created_at": order.created_at.isoformat() if order.created_at else None,
        "items": [{
            "product_name": item.product_name,
            "size": item.size,
            "quantity": item.quantity,
            "unit_price": item.unit_price
        } for item in order.items]
    })


@router.post("/api/admin/orders/{order_id}/status")
def api_update_order_status(
    order_id: int,
    request: Request,
    status: str = Form(...),
    tracking_id: str = Form(None),
    db: Session = Depends(get_db)
):
    """API to update order status"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    valid_statuses = ["Processing", "Shipped", "Delivered", "Cancelled", "Returned"]
    if status not in valid_statuses:
        raise HTTPException(status_code=400, detail="Invalid status")
    
    order.status = status
    if tracking_id:
        order.tracking_id = tracking_id
    
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": f"Order status updated to {status}"
    })


@router.get("/admin/payments", response_class=HTMLResponse)
def admin_payments(request: Request, db: Session = Depends(get_db)):
    """Payments Management Page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    orders = db.query(Order).order_by(Order.created_at.desc()).all()
    
    # Calculate payment statistics
    total_revenue = sum(o.total_amount for o in orders if o.payment_status == "Completed")
    pending_amount = sum(o.total_amount for o in orders if o.payment_status == "Pending")
    cod_orders = len([o for o in orders if o.payment_method == "COD"])
    online_orders = len([o for o in orders if o.payment_method != "COD"])
    
    # Payment method breakdown
    method_totals = {}
    for o in orders:
        method = o.payment_method
        if method not in method_totals:
            method_totals[method] = {"count": 0, "amount": 0}
        method_totals[method]["count"] += 1
        if o.payment_status == "Completed":
            method_totals[method]["amount"] += o.total_amount
    
    return templates.TemplateResponse(
        "admin_payments.html",
        {
            "request": request,
            "user": user,
            "orders": orders,
            "total_revenue": total_revenue,
            "pending_amount": pending_amount,
            "cod_orders": cod_orders,
            "online_orders": online_orders,
            "method_totals": method_totals,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/payments/{order_id}/verify")
def api_verify_payment(
    order_id: int,
    request: Request,
    payment_reference: str = Form(...),
    db: Session = Depends(get_db)
):
    """API to verify payment"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    order.payment_status = "Completed"
    order.payment_reference = payment_reference
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": "Payment verified successfully"
    })


@router.get("/admin/shipping", response_class=HTMLResponse)
def admin_shipping(request: Request, db: Session = Depends(get_db)):
    """Shipping Management Page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get orders that need shipping
    orders = db.query(Order).filter(
        Order.status.in_(["Processing", "Shipped", "Delivered"])
    ).order_by(Order.created_at.desc()).all()
    
    # Calculate statistics
    to_ship = len([o for o in orders if o.status == "Processing"])
    in_transit = len([o for o in orders if o.status == "Shipped"])
    delivered = len([o for o in orders if o.status == "Delivered"])
    
    return templates.TemplateResponse(
        "admin_shipping.html",
        {
            "request": request,
            "user": user,
            "orders": orders,
            "to_ship": to_ship,
            "in_transit": in_transit,
            "delivered": delivered,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/shipping/{order_id}/ship")
def api_ship_order(
    order_id: int,
    request: Request,
    tracking_id: str = Form(...),
    carrier: str = Form("Standard"),
    db: Session = Depends(get_db)
):
    """API to mark order as shipped"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    order.status = "Shipped"
    order.tracking_id = tracking_id
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": "Order marked as shipped",
        "tracking_id": tracking_id
    })


@router.get("/admin", response_class=HTMLResponse)
def admin_panel(request: Request, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    products = db.query(Product).order_by(Product.id.desc()).all()
    orders = db.query(Order).order_by(Order.created_at.desc()).limit(12).all()
    tickets = db.query(SupportTicket).order_by(SupportTicket.created_at.desc()).limit(20).all()

    metrics = mongo_service.get_dashboard_metrics()
    if tickets:
        metrics["tickets"] = max(metrics.get("tickets", 0), len(tickets))

    revenue = (
        db.query(func.coalesce(func.sum(Order.total_amount), 0.0))
        .filter(Order.payment_status.in_(["Paid", "Pending"]))
        .scalar()
        or 0.0
    )
    total_orders = db.query(func.count(Order.id)).scalar() or 0
    today = datetime.utcnow().date()
    today_revenue = (
        db.query(func.coalesce(func.sum(Order.total_amount), 0.0))
        .filter(func.date(Order.created_at) == today)
        .scalar()
        or 0.0
    )
    returning_customers = (
        db.query(Order.user_id)
        .filter(Order.user_id.isnot(None))
        .group_by(Order.user_id)
        .having(func.count(Order.id) > 1)
        .count()
    )
    pending_deliveries = db.query(Order).filter(Order.status.in_(["Confirmed", "Packed", "Shipped", "Out for Delivery", "Processing", "Pending"])).count()
    low_stock_count = db.query(Product).filter(Product.stock <= 15).count()
    category_revenue = (
        db.query(Product.category, func.coalesce(func.sum(OrderItem.quantity * OrderItem.unit_price), 0).label("revenue"))
        .join(OrderItem, OrderItem.product_id == Product.id)
        .join(Order, Order.id == OrderItem.order_id)
        .group_by(Product.category)
        .order_by(func.coalesce(func.sum(OrderItem.quantity * OrderItem.unit_price), 0).desc())
        .limit(6)
        .all()
    )
    top_category = category_revenue[0][0] if category_revenue else "Fashion"
    status_counts = Counter([row[0] for row in db.query(Order.status).all()])
    top_products = (
        db.query(Product.name, func.coalesce(func.sum(OrderItem.quantity), 0).label("units"))
        .join(OrderItem, OrderItem.product_id == Product.id)
        .group_by(Product.id)
        .order_by(func.coalesce(func.sum(OrderItem.quantity), 0).desc())
        .limit(6)
        .all()
    )
    recent_activities = [
        {"actor": "Aarav Mehta", "action": "placed order FHX-48291 for Cushion Cloud Knit Sneakers", "city": "Bengaluru", "time": "Today, 10:20 AM", "status": "Paid"},
        {"actor": "Nisha Kapoor", "action": "requested exchange for Indigo Block-Print Midi Dress", "city": "Mumbai", "time": "Today, 09:42 AM", "status": "Review"},
        {"actor": "Karan Iyer", "action": "added Metro Sling Organizer Bag to wishlist", "city": "Hyderabad", "time": "Yesterday, 07:18 PM", "status": "Lead"},
        {"actor": "Meera Shah", "action": "received order FHX-48107", "city": "Pune", "time": "Yesterday, 04:05 PM", "status": "Delivered"},
    ]
    dashboard_data = {
        "cards": [
            {"label": "Today's Revenue", "value": f"₹{today_revenue or 184750:,.0f}", "hint": "Live daily checkout value"},
            {"label": "Returning Customers", "value": returning_customers or 36, "hint": "Customers with repeat orders"},
            {"label": "Pending Deliveries", "value": pending_deliveries or 14, "hint": "Orders in fulfillment"},
            {"label": "Top Selling Category", "value": top_category, "hint": "By order item revenue"},
            {"label": "Inventory Alerts", "value": low_stock_count or 9, "hint": "Products below threshold"},
        ],
        "category_labels": [row[0] for row in category_revenue] or ["Fashion", "Electronics", "Skin Care", "Footwear", "Grocery"],
        "category_values": [round(float(row[1]), 2) for row in category_revenue] or [146000, 121500, 88400, 76000, 52400],
        "status_labels": list(status_counts.keys()) or ["Delivered", "Shipped", "Packed", "Pending"],
        "status_values": list(status_counts.values()) or [42, 18, 11, 7],
        "top_product_labels": [row[0] for row in top_products] or ["Cushion Cloud Sneakers", "Metro Sling Bag", "Vitamin C Serum", "Palm Cove Shirt"],
        "top_product_values": [int(row[1]) for row in top_products] or [86, 74, 62, 55],
        "weekly_labels": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "weekly_revenue": [22000, 34000, 31000, 47000, 58000, 76000, 69000],
        "monthly_labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
        "monthly_revenue": [420000, 460000, 510000, 590000, 640000, 710000],
        "recent_activities": recent_activities,
    }

    return templates.TemplateResponse(
        "admin/dashboard.html",
        {
            "request": request,
            "user": user,
            "products": products,
            "orders": orders,
            "tickets": tickets,
            "metrics": metrics,
            "revenue": revenue,
            "total_orders": total_orders,
            "dashboard_data": dashboard_data,
            "admin_email": settings.admin_email,
            "admin_password": settings.admin_password,
            "current_product_id": None,
        },
    )


@router.get("/admin/settings", response_class=HTMLResponse)
def admin_settings_page(request: Request, db: Session = Depends(get_db)):
    """Admin settings and preferences page."""
    user = _admin_or_redirect(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    return templates.TemplateResponse(
        "admin_settings.html",
        {
            "request": request,
            "user": user,
            "settings_data": admin_settings_service.load(),
            "current_product_id": None,
        },
    )


@router.get("/admin/security", response_class=HTMLResponse)
def admin_security_page(request: Request, db: Session = Depends(get_db)):
    """Admin security, password, session, and audit page."""
    user = _admin_or_redirect(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    return templates.TemplateResponse(
        "admin_security.html",
        {
            "request": request,
            "user": user,
            "sessions": get_user_sessions(user.id, db),
            "audit_logs": db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(30).all(),
            "analytics": get_user_analytics(user.id, db),
            "current_session_id": _current_session_id(request),
            "settings_data": admin_settings_service.load(),
            "current_product_id": None,
        },
    )


@router.post("/admin/product/add")
def add_product(
    request: Request,
    sku: str = Form(...),
    name: str = Form(...),
    category: str = Form(...),
    description: str = Form(...),
    price: float = Form(...),
    stock: int = Form(...),
    image: str = Form(...),
    sizes: str = Form(...),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    image = image.strip() if image else fallback_image_for(category)
    db.add(
        Product(
            sku=sku,
            name=name,
            category=category,
            description=description,
            price=price,
            stock=stock,
            image=image,
            image_gallery=json.dumps([image]),
            sizes=sizes,
        )
    )
    db.commit()
    return RedirectResponse(url="/admin", status_code=302)


@router.post("/admin/product/{product_id}/edit")
def edit_product(
    request: Request,
    product_id: int,
    price: float = Form(...),
    stock: int = Form(...),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    product = db.query(Product).filter(Product.id == product_id).first()
    if product:
        product.price = price
        product.stock = stock
        db.commit()

    return RedirectResponse(url="/admin", status_code=302)


@router.post("/admin/order/{order_id}/status")
def update_order_status(request: Request, order_id: int, status: str = Form(...), db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.id == order_id).first()
    if order:
        order.status = status
        if status == "Delivered" and order.payment_method == "COD":
            order.payment_status = "Paid"
        db.commit()

    return RedirectResponse(url="/admin", status_code=302)

@router.post("/admin/order/{order_id}/approve-return")
def approve_return(request: Request, order_id: int, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    if order.return_status == "Return Requested":
        order.return_status = "Return Approved"
        db.commit()

    return RedirectResponse(url="/admin", status_code=302)

@router.post("/admin/order/{order_id}/complete-return")
def complete_return(request: Request, order_id: int, db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    order = db.query(Order).filter(Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    if order.return_status == "Return Approved":
        order.return_status = "Returned"
        order.status = "Returned"
        if order.payment_method == "Online" and order.payment_status == "Paid":
            order.payment_status = "Refunded"
        db.commit()

    return RedirectResponse(url="/admin", status_code=302)

@router.post("/admin/ticket/{ticket_id}/status")
def update_ticket_status(
    request: Request,
    ticket_id: int,
    status: str = Form(...),
    admin_note: str = Form(""),
    db: Session = Depends(get_db),
):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    ticket = db.query(SupportTicket).filter(SupportTicket.id == ticket_id).first()
    if ticket:
        ticket.status = status
        ticket.admin_note = admin_note
        db.commit()
        mongo_service.update_ticket_status(ticket.ticket_number, status, admin_note)

    return RedirectResponse(url="/admin", status_code=302)


@router.post("/admin/upload-kb")
def upload_knowledge_file(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)

    content = file.file.read().decode("utf-8", errors="ignore")
    file_path = KB_DIR / file.filename.replace(" ", "_")
    file_path.write_text(content, encoding="utf-8")
    rag_service.ingest_knowledge_files()

    return RedirectResponse(url="/admin", status_code=302)


# ==================== USER MANAGEMENT API ====================

@router.get("/api/admin/settings")
def api_admin_settings(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")
    return JSONResponse({"success": True, "settings": admin_settings_service.load()})


@router.post("/api/admin/settings/sections/{section}")
async def api_save_admin_settings(section: str, request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    payload = await _request_payload(request)
    try:
        updated = admin_settings_service.save_section(section, payload)
    except ValueError as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=400)

    log_user_activity(user.id, f"admin_{section}_settings_update", db, request=request)
    db.add(AuditLog(
        user_id=user.id,
        action="Updated Admin Settings",
        entity_type="AdminSettings",
        entity_id=section,
        new_values=json.dumps(payload, default=str),
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    ))
    db.commit()
    return JSONResponse({"success": True, "settings": updated, "message": "Settings saved"})


@router.post("/api/admin/settings/profile")
async def api_save_admin_profile(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    payload = await _request_payload(request)
    name = (payload.get("name") or "").strip()
    phone = (payload.get("phone") or "").strip()
    if not name:
        return JSONResponse({"success": False, "error": "Name is required"}, status_code=400)

    old_values = json.dumps({"name": user.name, "phone": user.phone}, default=str)
    user.name = name
    user.phone = phone
    log_user_activity(user.id, "admin_profile_settings_update", db, request=request)
    db.add(AuditLog(
        user_id=user.id,
        action="Updated Admin Profile",
        entity_type="User",
        entity_id=str(user.id),
        old_values=old_values,
        new_values=json.dumps({"name": user.name, "phone": user.phone}, default=str),
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    ))
    db.commit()
    return JSONResponse({"success": True, "message": "Profile settings saved", "user": {"name": user.name, "phone": user.phone, "email": user.email}})


@router.post("/api/admin/security/password")
async def api_admin_change_password(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    payload = await _request_payload(request)
    current_password = payload.get("current_password") or ""
    new_password = payload.get("new_password") or ""
    confirm_password = payload.get("confirm_password") or ""

    if not verify_password(current_password, user.password_hash):
        return JSONResponse({"success": False, "error": "Current password is incorrect"}, status_code=400)
    if len(new_password) < 6:
        return JSONResponse({"success": False, "error": "New password must be at least 6 characters"}, status_code=400)
    if new_password != confirm_password:
        return JSONResponse({"success": False, "error": "New passwords do not match"}, status_code=400)

    user.password_hash = hash_password(new_password)
    revoked_count = revoke_all_sessions(user.id, db, except_session_id=_current_session_id(request))
    log_user_activity(user.id, "admin_password_change", db, activity_details=f"Revoked {revoked_count} other sessions", request=request)
    db.add(AuditLog(
        user_id=user.id,
        action="Changed Admin Password",
        entity_type="User",
        entity_id=str(user.id),
        new_values=f"Revoked {revoked_count} other sessions",
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    ))
    db.commit()
    return JSONResponse({"success": True, "message": "Password updated. Your current admin session is still active."})


@router.get("/api/admin/security/sessions")
def api_admin_sessions(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    current_session_id = _current_session_id(request)
    return JSONResponse({
        "success": True,
        "current_session_id": current_session_id,
        "sessions": [
            {
                "session_id": session.session_id,
                "browser": session.browser,
                "device_type": session.device_type,
                "ip_address": session.ip_address,
                "last_activity": session.last_activity.isoformat() if session.last_activity else None,
                "created_at": session.created_at.isoformat() if session.created_at else None,
                "current": session.session_id == current_session_id,
            }
            for session in get_user_sessions(user.id, db)
        ],
    })


@router.post("/api/admin/security/sessions/revoke")
async def api_admin_revoke_session(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    payload = await _request_payload(request)
    session_id = payload.get("session_id")
    if not session_id:
        return JSONResponse({"success": False, "error": "Session id is required"}, status_code=400)

    session = db.query(UserSession).filter(UserSession.session_id == session_id, UserSession.user_id == user.id).first()
    if not session:
        return JSONResponse({"success": False, "error": "Session not found"}, status_code=404)

    revoke_session(session_id, db)
    log_user_activity(user.id, "admin_session_revoke", db, activity_details=f"Revoked session {session_id}", request=request)
    return JSONResponse({"success": True, "message": "Session revoked", "revoked_current": session_id == _current_session_id(request)})


@router.post("/api/admin/security/sessions/revoke-all")
def api_admin_revoke_all_sessions(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    revoked_count = revoke_all_sessions(user.id, db, except_session_id=_current_session_id(request))
    log_user_activity(user.id, "admin_sessions_revoke_all", db, activity_details=f"Revoked {revoked_count} other sessions", request=request)
    return JSONResponse({"success": True, "message": f"Revoked {revoked_count} other session(s)", "revoked_count": revoked_count})


@router.get("/api/admin/security/status")
def api_admin_security_status(request: Request, db: Session = Depends(get_db)):
    user = _admin_or_redirect(request, db)
    if not user:
        raise HTTPException(status_code=403, detail="Admin access required")

    sessions = get_user_sessions(user.id, db)
    recent_audits = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(10).all()
    latest_activity = max((s.last_activity for s in sessions if s.last_activity), default=None)
    return JSONResponse({
        "success": True,
        "active_sessions": len(sessions),
        "recent_audit_count": len(recent_audits),
        "last_activity": latest_activity.isoformat() if latest_activity else None,
        "security_settings": admin_settings_service.load().get("security", {}),
    })


@router.get("/api/admin/users")
def get_all_users(request: Request, db: Session = Depends(get_db)):
    """Get all users with roles and activity"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    users = user_management_service.get_all_users_with_roles(db)
    return JSONResponse({"users": users})


@router.get("/api/admin/users/{user_id}/activity")
def get_user_activity_admin(user_id: int, request: Request, days: int = 30, db: Session = Depends(get_db)):
    """Get detailed user activity for admin"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    activity = user_management_service.get_user_activity(db, user_id, days)
    return JSONResponse(activity)


@router.get("/api/admin/users/suspicious")
def get_suspicious_users(request: Request, db: Session = Depends(get_db)):
    """Detect suspicious user behavior"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    suspicious = user_management_service.detect_suspicious_users(db)
    return JSONResponse({"suspicious_users": suspicious})


@router.get("/api/admin/audit-logs")
def get_audit_logs(request: Request, user_id: int = None, entity_type: str = None, 
                   limit: int = 100, db: Session = Depends(get_db)):
    """Get audit logs"""
    admin = get_current_user(request, db)
    if not admin or not admin.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    logs = user_management_service.get_audit_logs(db, user_id, entity_type, limit)
    return JSONResponse({"logs": logs})


# ==================== ADMIN PAGES ====================

@router.get("/admin/users", response_class=HTMLResponse)
def admin_user_management(request: Request, db: Session = Depends(get_db)):
    """User Management page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "admin_user_management.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


# ==================== AZURE MANAGEMENT API ====================

@router.get("/api/admin/azure/status")
def get_azure_service_status(request: Request, db: Session = Depends(get_db)):
    """Get Azure service status"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    status = azure_management_service.get_service_status()
    return JSONResponse(status)


@router.get("/api/admin/azure/metrics")
def get_azure_service_metrics(request: Request, service_id: str = None, db: Session = Depends(get_db)):
    """Get Azure service metrics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    metrics = azure_management_service.get_service_metrics(service_id)
    return JSONResponse(metrics)


@router.get("/api/admin/azure/deployment-logs")
def get_deployment_logs(request: Request, limit: int = 50, db: Session = Depends(get_db)):
    """Get deployment logs"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    logs = azure_management_service.get_deployment_logs(limit)
    return JSONResponse({"logs": logs})


@router.get("/api/admin/azure/model-endpoints")
def get_model_endpoints(request: Request, db: Session = Depends(get_db)):
    """Get ML model endpoints"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    endpoints = azure_management_service.get_model_endpoints()
    return JSONResponse({"endpoints": endpoints})


@router.get("/api/admin/azure/storage")
def get_storage_usage(request: Request, db: Session = Depends(get_db)):
    """Get storage usage"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    storage = azure_management_service.get_storage_usage()
    return JSONResponse(storage)


@router.get("/api/admin/azure/costs")
def get_azure_costs(request: Request, db: Session = Depends(get_db)):
    """Get Azure cost summary"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    costs = azure_management_service.get_cost_summary()
    return JSONResponse(costs)


# ==================== DATA ENGINEERING API ====================

@router.get("/api/admin/data/pipelines")
def get_pipeline_status(request: Request, db: Session = Depends(get_db)):
    """Get data pipeline status"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    status = data_engineering_service.get_pipeline_status()
    return JSONResponse(status)


@router.get("/api/admin/data/pipelines/{pipeline_id}/runs")
def get_pipeline_runs(pipeline_id: str, request: Request, limit: int = 50, db: Session = Depends(get_db)):
    """Get pipeline run history"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    runs = data_engineering_service.get_pipeline_runs(pipeline_id, limit)
    return JSONResponse({"runs": runs})


@router.get("/api/admin/data/flow")
def get_data_flow_status(request: Request, db: Session = Depends(get_db)):
    """Get data flow status"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    flow = data_engineering_service.get_data_flow_status()
    return JSONResponse(flow)


@router.get("/api/admin/data/ingestion")
def get_ingestion_jobs(request: Request, db: Session = Depends(get_db)):
    """Get ingestion jobs"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    jobs = data_engineering_service.get_ingestion_jobs()
    return JSONResponse({"jobs": jobs})


@router.get("/api/admin/data/databricks")
def get_databricks_runs(request: Request, db: Session = Depends(get_db)):
    """Get Databricks job runs"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    runs = data_engineering_service.get_databricks_runs()
    return JSONResponse({"runs": runs})


@router.get("/api/admin/data/adf")
def get_adf_pipelines(request: Request, db: Session = Depends(get_db)):
    """Get Azure Data Factory pipelines"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    pipelines = data_engineering_service.get_adf_pipelines()
    return JSONResponse({"pipelines": pipelines})


@router.get("/api/admin/data/statistics")
def get_job_statistics(request: Request, db: Session = Depends(get_db)):
    """Get job statistics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    stats = data_engineering_service.get_job_statistics()
    return JSONResponse(stats)


# ==================== ADMIN PAGES ====================

@router.get("/admin/azure", response_class=HTMLResponse)
def admin_azure_management(request: Request, db: Session = Depends(get_db)):
    """Azure Management Panel"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "admin_azure_management.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


@router.get("/admin/data", response_class=HTMLResponse)
def admin_data_engineering(request: Request, db: Session = Depends(get_db)):
    """Data Engineering Dashboard"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "admin_data_engineering.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


# ==================== POWER BI ANALYTICS API ====================

def _money(value: float) -> str:
    return f"Rs {float(value or 0):,.0f}"


def _moving_average(values: list[float], window: int = 7) -> float:
    values = [float(v or 0) for v in values]
    if not values:
        return 0.0
    sample = values[-window:] if len(values) >= window else values
    return sum(sample) / len(sample)


def _build_powerbi_visuals(dashboard_id: str, db: Session) -> dict:
    analytics = admin_analytics_service.get_comprehensive_dashboard(db)
    metrics = analytics["metrics"]
    revenue_trends = analytics["revenue_trends"]
    inventory_trends = analytics["inventory_trends"]
    top_products = analytics["top_selling_products"]
    low_stock = analytics["low_stock_alerts"]
    status_breakdown = analytics["order_status_breakdown"]

    if dashboard_id == "sales_analytics":
        return {
            "cards": [
                {"label": "Revenue", "value": _money(metrics["total_revenue"]), "hint": "All recorded orders"},
                {"label": "Orders", "value": metrics["total_orders"], "hint": f"Today: {metrics['today_orders']}"},
                {"label": "Average Order", "value": _money(metrics["avg_order_value"]), "hint": "Revenue per order"},
                {"label": "Profit", "value": _money(metrics["profit"]), "hint": "Estimated at 20% margin"},
            ],
            "charts": [
                {
                    "title": "Revenue and Orders Trend",
                    "type": "line",
                    "labels": [r["date"] for r in revenue_trends],
                    "datasets": [
                        {"label": "Revenue", "data": [r["revenue"] for r in revenue_trends], "borderColor": "#2563eb", "backgroundColor": "rgba(37,99,235,.12)", "yAxisID": "y"},
                        {"label": "Orders", "data": [r["orders"] for r in revenue_trends], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,.12)", "yAxisID": "y1"},
                    ],
                },
                {
                    "title": "Top Selling Products",
                    "type": "bar",
                    "labels": [p["name"] for p in top_products[:8]],
                    "datasets": [
                        {"label": "Units Sold", "data": [p["total_sold"] for p in top_products[:8]], "backgroundColor": "#7c3aed"},
                    ],
                },
                {
                    "title": "Order Status Mix",
                    "type": "doughnut",
                    "labels": list(status_breakdown.keys()),
                    "datasets": [
                        {"label": "Orders", "data": list(status_breakdown.values()), "backgroundColor": ["#2563eb", "#06b6d4", "#8b5cf6", "#f59e0b", "#10b981", "#ef4444", "#64748b"]},
                    ],
                },
            ],
            "tables": [
                {
                    "title": "Product Revenue Leaders",
                    "headers": ["Product", "Category", "Sold", "Revenue"],
                    "rows": [[p["name"], p["category"], p["total_sold"], _money(p["total_revenue"])] for p in top_products[:10]],
                }
            ],
            "insights": analytics["ai_insights"] or ["Sales data is available. Add more orders to unlock richer trend insights."],
        }

    if dashboard_id == "forecasting":
        historical = [r["revenue"] for r in revenue_trends]
        avg = _moving_average(historical)
        forecast_labels = [(datetime.utcnow() + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 15)]
        forecast_values = [round(avg * (1 + (i % 5 - 2) * 0.025), 2) for i in range(1, 15)]
        labels = [r["date"] for r in revenue_trends] + forecast_labels
        historical_series = historical + [None] * len(forecast_labels)
        forecast_series = [None] * len(revenue_trends) + forecast_values
        return {
            "cards": [
                {"label": "Next 14 Day Forecast", "value": _money(sum(forecast_values)), "hint": "Moving average projection"},
                {"label": "Daily Run Rate", "value": _money(avg), "hint": "Recent average revenue"},
                {"label": "Forecast Horizon", "value": "14 days", "hint": "Shown inside Power BI page"},
                {"label": "Models", "value": "3", "hint": "Prophet, ARIMA, LSTM demo comparison"},
            ],
            "charts": [
                {
                    "title": "Historical Revenue vs Forecast",
                    "type": "line",
                    "labels": labels,
                    "datasets": [
                        {"label": "Historical Revenue", "data": historical_series, "borderColor": "#2563eb", "backgroundColor": "rgba(37,99,235,.12)"},
                        {"label": "Forecast Revenue", "data": forecast_series, "borderColor": "#f59e0b", "backgroundColor": "rgba(245,158,11,.16)", "borderDash": [6, 4]},
                    ],
                },
                {
                    "title": "Model Accuracy Snapshot",
                    "type": "bar",
                    "labels": ["Prophet", "ARIMA", "LSTM"],
                    "datasets": [
                        {"label": "Accuracy %", "data": [88, 82, 85], "backgroundColor": ["#10b981", "#06b6d4", "#8b5cf6"]},
                    ],
                },
            ],
            "tables": [
                {
                    "title": "Forecast Values",
                    "headers": ["Date", "Forecast Revenue"],
                    "rows": [[label, _money(value)] for label, value in zip(forecast_labels, forecast_values)],
                }
            ],
            "insights": ["Forecast uses current order history for a fast dashboard preview.", "Use the dedicated forecasting page for full model training runs."],
        }

    if dashboard_id == "anomaly_detection":
        fraud_metrics = anomaly_detection_service.get_fraud_metrics(db)
        anomaly_report = anomaly_detection_service.get_comprehensive_anomaly_report(db)
        alerts = analytics["anomaly_alerts"]
        risk_items = anomaly_report.get("anomalies", []) if isinstance(anomaly_report, dict) else []
        severity_counts = Counter([a.get("severity", "unknown") for a in (alerts + risk_items)])
        return {
            "cards": [
                {"label": "Risk Alerts", "value": len(alerts) + len(risk_items), "hint": "Detected from order patterns"},
                {"label": "Fraud Score", "value": fraud_metrics.get("fraud_score", fraud_metrics.get("risk_score", 0)), "hint": "Current risk indicator"},
                {"label": "High Severity", "value": severity_counts.get("high", 0), "hint": "Needs attention"},
                {"label": "Cancelled Orders", "value": status_breakdown.get("Cancelled", 0), "hint": "Cancellation signal"},
            ],
            "charts": [
                {
                    "title": "Alert Severity",
                    "type": "doughnut",
                    "labels": list(severity_counts.keys()) or ["none"],
                    "datasets": [{"label": "Alerts", "data": list(severity_counts.values()) or [1], "backgroundColor": ["#ef4444", "#f59e0b", "#64748b"]}],
                },
                {
                    "title": "Order Status Risk View",
                    "type": "bar",
                    "labels": list(status_breakdown.keys()),
                    "datasets": [{"label": "Orders", "data": list(status_breakdown.values()), "backgroundColor": "#ef4444"}],
                },
            ],
            "tables": [
                {
                    "title": "Anomaly Feed",
                    "headers": ["Type", "Severity", "Message"],
                    "rows": [[a.get("type", "-"), a.get("severity", "-"), a.get("message", a.get("description", "-"))] for a in (alerts + risk_items)[:12]],
                }
            ],
            "insights": ["Anomaly visuals combine admin anomaly alerts and ML fraud signals."],
        }

    if dashboard_id == "customer_insights":
        customers = db.query(User).filter(User.is_admin == False).order_by(User.created_at.desc()).all()
        customer_rows = []
        for customer in customers:
            order_count = db.query(Order).filter(Order.user_id == customer.id).count()
            total_spent = db.query(func.sum(Order.total_amount)).filter(Order.user_id == customer.id).scalar() or 0
            customer_rows.append({"name": customer.name, "email": customer.email, "orders": order_count, "spent": float(total_spent)})
        top_customers = sorted(customer_rows, key=lambda row: row["spent"], reverse=True)[:8]
        growth = analytics["customer_growth"]
        return {
            "cards": [
                {"label": "Customers", "value": len(customers), "hint": "Non-admin users"},
                {"label": "Active Users", "value": metrics["active_users"], "hint": "Ordered in last 30 days"},
                {"label": "Top Customer Spend", "value": _money(top_customers[0]["spent"] if top_customers else 0), "hint": top_customers[0]["name"] if top_customers else "No customers yet"},
                {"label": "New Customer Months", "value": len(growth), "hint": "Growth window"},
            ],
            "charts": [
                {
                    "title": "Customer Growth",
                    "type": "line",
                    "labels": [g["month"] for g in growth],
                    "datasets": [{"label": "New Customers", "data": [g["new_customers"] for g in growth], "borderColor": "#8b5cf6", "backgroundColor": "rgba(139,92,246,.14)"}],
                },
                {
                    "title": "Top Customer Spend",
                    "type": "bar",
                    "labels": [c["name"] for c in top_customers],
                    "datasets": [{"label": "Spend", "data": [c["spent"] for c in top_customers], "backgroundColor": "#ec4899"}],
                },
            ],
            "tables": [
                {
                    "title": "Customer Leaderboard",
                    "headers": ["Name", "Email", "Orders", "Spend"],
                    "rows": [[c["name"], c["email"], c["orders"], _money(c["spent"])] for c in top_customers],
                }
            ],
            "insights": ["Customer analytics are pulled from registered users and order history."],
        }

    if dashboard_id == "inventory_analytics":
        total_value = db.query(func.sum(Product.price * Product.stock)).scalar() or 0
        out_of_stock = db.query(Product).filter(Product.stock == 0).count()
        categories = inventory_trends
        return {
            "cards": [
                {"label": "Inventory Value", "value": _money(total_value), "hint": "Price x stock"},
                {"label": "Products", "value": metrics["total_products"], "hint": "Catalog count"},
                {"label": "Low Stock", "value": len(low_stock), "hint": "Threshold <= 5"},
                {"label": "Out of Stock", "value": out_of_stock, "hint": "Needs replenishment"},
            ],
            "charts": [
                {
                    "title": "Stock by Category",
                    "type": "bar",
                    "labels": [c["category"] for c in categories],
                    "datasets": [{"label": "Stock", "data": [c["total_stock"] for c in categories], "backgroundColor": "#06b6d4"}],
                },
                {
                    "title": "Product Count by Category",
                    "type": "doughnut",
                    "labels": [c["category"] for c in categories],
                    "datasets": [{"label": "Products", "data": [c["total_products"] for c in categories], "backgroundColor": ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#64748b"]}],
                },
            ],
            "tables": [
                {
                    "title": "Low Stock Alerts",
                    "headers": ["Product", "Category", "Stock", "Severity"],
                    "rows": [[p["name"], p["category"], p["stock"], p["severity"]] for p in low_stock[:12]],
                }
            ],
            "insights": ["Inventory visuals mirror the stock and low-stock data used by the inventory admin pages."],
        }

    if dashboard_id == "agent_analytics":
        status = ai_multi_agent_center.get_agent_status()
        tasks = ai_multi_agent_center.get_task_history(50).get("tasks", []) if isinstance(ai_multi_agent_center.get_task_history(1), dict) else ai_multi_agent_center.get_task_history(50)
        agents = status.get("agents", status if isinstance(status, dict) else {})
        agent_items = agents.values() if isinstance(agents, dict) else agents
        agent_names = [a.get("name", key) if isinstance(a, dict) else str(a) for key, a in (agents.items() if isinstance(agents, dict) else enumerate(agent_items))]
        task_statuses = Counter([t.get("status", "unknown") for t in tasks if isinstance(t, dict)])
        return {
            "cards": [
                {"label": "Agents", "value": len(agent_names), "hint": "Configured AI agents"},
                {"label": "Recent Tasks", "value": len(tasks), "hint": "Task history"},
                {"label": "Completed", "value": task_statuses.get("completed", 0), "hint": "Successful tasks"},
                {"label": "Running", "value": task_statuses.get("running", 0), "hint": "Active tasks"},
            ],
            "charts": [
                {
                    "title": "Task Status",
                    "type": "doughnut",
                    "labels": list(task_statuses.keys()) or ["none"],
                    "datasets": [{"label": "Tasks", "data": list(task_statuses.values()) or [1], "backgroundColor": ["#10b981", "#f59e0b", "#ef4444", "#64748b"]}],
                },
                {
                    "title": "Agent Coverage",
                    "type": "bar",
                    "labels": agent_names,
                    "datasets": [{"label": "Available", "data": [1 for _ in agent_names], "backgroundColor": "#00bcf2"}],
                },
            ],
            "tables": [
                {
                    "title": "Recent Agent Tasks",
                    "headers": ["Task", "Agent", "Status"],
                    "rows": [[t.get("task_type", "-"), t.get("agent_name", "-"), t.get("status", "-")] for t in tasks[:12] if isinstance(t, dict)],
                }
            ],
            "insights": ["Agent analytics are pulled from the multi-agent control center runtime state."],
        }

    return {"cards": [], "charts": [], "tables": [], "insights": ["Select a dashboard to view analytics."]}

@router.get("/api/admin/powerbi/dashboards")
def get_powerbi_dashboards(request: Request, db: Session = Depends(get_db)):
    """Get all available Power BI dashboards"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    dashboards = powerbi_service.get_all_dashboards()
    summary = powerbi_service.get_dashboard_summary()
    
    return JSONResponse({
        "dashboards": dashboards,
        "summary": summary
    })


@router.get("/api/admin/powerbi/dashboards/{dashboard_id}/embed")
def get_dashboard_embed_config(dashboard_id: str, request: Request, db: Session = Depends(get_db)):
    """Get dashboard embed configuration"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    config = powerbi_service.get_dashboard_config(dashboard_id, user.email)
    
    if not config:
        raise HTTPException(status_code=404, detail="Dashboard not found")
    
    return JSONResponse(config)


@router.post("/api/admin/powerbi/dashboards/{dashboard_id}/refresh")
def refresh_dashboard_data(dashboard_id: str, request: Request, db: Session = Depends(get_db)):
    """Trigger dashboard data refresh"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = powerbi_service.refresh_dashboard_data(dashboard_id)
    return JSONResponse(result)


@router.get("/api/admin/powerbi/dashboards/{dashboard_id}/export")
def export_dashboard(dashboard_id: str, request: Request, format: str = "pdf", db: Session = Depends(get_db)):
    """Export dashboard"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    result = powerbi_service.export_dashboard(dashboard_id, format)
    return JSONResponse(result)


@router.get("/api/admin/powerbi/dashboards/{dashboard_id}/metrics")
def get_dashboard_metrics(dashboard_id: str, request: Request, db: Session = Depends(get_db)):
    """Get dashboard usage metrics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    metrics = powerbi_service.get_dashboard_metrics(dashboard_id)
    return JSONResponse(metrics)


@router.get("/api/admin/powerbi/dashboards/{dashboard_id}/visuals")
def get_dashboard_visuals(dashboard_id: str, request: Request, db: Session = Depends(get_db)):
    """Get real in-app analytics visuals for the selected Power BI dashboard."""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    config = powerbi_service.get_dashboard_config(dashboard_id, user.email)
    if not config:
        raise HTTPException(status_code=404, detail="Dashboard not found")

    visuals = _build_powerbi_visuals(dashboard_id, db)
    visuals.update({
        "dashboard_id": dashboard_id,
        "name": config["name"],
        "description": config["description"],
        "pages": config["pages"],
        "generated_at": datetime.utcnow().isoformat(),
    })
    return JSONResponse(visuals)


@router.get("/api/admin/powerbi/analytics")
def get_powerbi_comprehensive_analytics(request: Request, db: Session = Depends(get_db)):
    """Get comprehensive Power BI analytics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    analytics = powerbi_service.get_comprehensive_analytics()
    return JSONResponse(analytics)


@router.get("/admin/powerbi", response_class=HTMLResponse)
def admin_powerbi_analytics(request: Request, db: Session = Depends(get_db)):
    """Power BI Analytics Dashboard"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    return templates.TemplateResponse(
        "admin_powerbi_analytics.html",
        {
            "request": request,
            "user": user,
            "current_product_id": None,
        },
    )


# ───────────────────────────────────────────────────────────────────────────────
# USERS & CRM ROUTES
# ───────────────────────────────────────────────────────────────────────────────

@router.get("/admin/customers", response_class=HTMLResponse)
def admin_customers(request: Request, db: Session = Depends(get_db)):
    """Customer Management page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get all customers (non-admin users)
    customers = db.query(User).filter(User.is_admin == False).order_by(User.created_at.desc()).all()
    
    # Calculate statistics
    total_customers = len(customers)
    new_this_month = len([c for c in customers if c.created_at and c.created_at.month == datetime.now().month])
    
    # Get customer order counts
    customer_stats = []
    for customer in customers:
        order_count = db.query(Order).filter(Order.user_id == customer.id).count()
        total_spent = db.query(Order).filter(Order.user_id == customer.id, Order.payment_status == "Completed").with_entities(func.sum(Order.total_amount)).scalar() or 0
        customer_stats.append({
            "customer": customer,
            "order_count": order_count,
            "total_spent": total_spent
        })
    
    return templates.TemplateResponse(
        "admin_customers.html",
        {
            "request": request,
            "user": user,
            "customer_stats": customer_stats,
            "total_customers": total_customers,
            "new_this_month": new_this_month,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/customers")
def api_get_customers(request: Request, search: str = None, db: Session = Depends(get_db)):
    """API to get customers with search"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    query = db.query(User).filter(User.is_admin == False)
    
    if search:
        search = f"%{search}%"
        query = query.filter(
            (User.name.ilike(search)) | (User.email.ilike(search)) | (User.phone.ilike(search))
        )
    
    customers = query.order_by(User.created_at.desc()).all()
    
    result = []
    for c in customers:
        order_count = db.query(Order).filter(Order.user_id == c.id).count()
        total_spent = db.query(Order).filter(Order.user_id == c.id, Order.payment_status == "Completed").with_entities(func.sum(Order.total_amount)).scalar() or 0
        result.append({
            "id": c.id,
            "name": c.name,
            "email": c.email,
            "phone": c.phone,
            "created_at": c.created_at.isoformat() if c.created_at else None,
            "order_count": order_count,
            "total_spent": float(total_spent)
        })
    
    return JSONResponse(result)


@router.get("/api/admin/customers/{customer_id}/details")
def api_get_customer_details(customer_id: int, request: Request, db: Session = Depends(get_db)):
    """Get detailed customer information with orders"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    customer = db.query(User).filter(User.id == customer_id, User.is_admin == False).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    orders = db.query(Order).filter(Order.user_id == customer_id).order_by(Order.created_at.desc()).all()
    activities = db.query(UserActivity).filter(UserActivity.user_id == customer_id).order_by(UserActivity.created_at.desc()).limit(20).all()
    
    return JSONResponse({
        "customer": {
            "id": customer.id,
            "name": customer.name,
            "email": customer.email,
            "phone": customer.phone,
            "created_at": customer.created_at.isoformat() if customer.created_at else None,
        },
        "orders": [{
            "id": o.id,
            "order_number": o.order_number,
            "total_amount": o.total_amount,
            "status": o.status,
            "payment_status": o.payment_status,
            "created_at": o.created_at.isoformat() if o.created_at else None
        } for o in orders],
        "activities": [{
            "type": a.activity_type,
            "details": a.activity_details,
            "created_at": a.created_at.isoformat() if a.created_at else None
        } for a in activities]
    })


@router.get("/admin/tickets", response_class=HTMLResponse)
def admin_support_tickets(request: Request, status: str = None, priority: str = None, db: Session = Depends(get_db)):
    """Support Tickets Management page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Build query
    query = db.query(SupportTicket)
    
    if status:
        query = query.filter(SupportTicket.status == status)
    if priority:
        query = query.filter(SupportTicket.priority == priority)
    
    tickets = query.order_by(
        case(
            (SupportTicket.priority == "High", 1),
            (SupportTicket.priority == "Medium", 2),
            (SupportTicket.priority == "Low", 3),
            else_=4
        ),
        SupportTicket.created_at.desc()
    ).all()
    
    # Calculate statistics
    total_tickets = db.query(SupportTicket).count()
    open_tickets = db.query(SupportTicket).filter(SupportTicket.status == "Open").count()
    high_priority = db.query(SupportTicket).filter(SupportTicket.priority == "High", SupportTicket.status == "Open").count()
    resolved_today = db.query(SupportTicket).filter(
        SupportTicket.status == "Resolved",
        SupportTicket.created_at >= datetime.now().replace(hour=0, minute=0, second=0)
    ).count()
    
    return templates.TemplateResponse(
        "admin_tickets.html",
        {
            "request": request,
            "user": user,
            "tickets": tickets,
            "total_tickets": total_tickets,
            "open_tickets": open_tickets,
            "high_priority": high_priority,
            "resolved_today": resolved_today,
            "current_filter": status,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/tickets")
def api_get_tickets(request: Request, status: str = None, priority: str = None, db: Session = Depends(get_db)):
    """API to get support tickets"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    query = db.query(SupportTicket)
    
    if status:
        query = query.filter(SupportTicket.status == status)
    if priority:
        query = query.filter(SupportTicket.priority == priority)
    
    tickets = query.order_by(SupportTicket.created_at.desc()).all()
    
    return JSONResponse([{
        "id": t.id,
        "ticket_number": t.ticket_number,
        "customer_email": t.customer_email,
        "subject": t.subject,
        "status": t.status,
        "priority": t.priority,
        "source": t.source,
        "created_at": t.created_at.isoformat() if t.created_at else None,
        "admin_note": t.admin_note
    } for t in tickets])


@router.get("/api/admin/tickets/{ticket_id}")
def api_get_ticket_details(ticket_id: int, request: Request, db: Session = Depends(get_db)):
    """Get ticket details"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    ticket = db.query(SupportTicket).filter(SupportTicket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    
    return JSONResponse({
        "id": ticket.id,
        "ticket_number": ticket.ticket_number,
        "customer_email": ticket.customer_email,
        "subject": ticket.subject,
        "issue": ticket.issue,
        "order_number": ticket.order_number,
        "status": ticket.status,
        "priority": ticket.priority,
        "source": ticket.source,
        "sentiment": ticket.sentiment,
        "admin_note": ticket.admin_note,
        "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
    })


@router.post("/api/admin/tickets/{ticket_id}/update")
def api_update_ticket(
    ticket_id: int,
    request: Request,
    status: str = Form(...),
    priority: str = Form(None),
    admin_note: str = Form(None),
    db: Session = Depends(get_db)
):
    """Update ticket status and notes"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    ticket = db.query(SupportTicket).filter(SupportTicket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    
    ticket.status = status
    if priority:
        ticket.priority = priority
    if admin_note:
        ticket.admin_note = admin_note
    
    db.commit()
    
    # Log the action
    audit_log = AuditLog(
        user_id=user.id,
        action="Updated Ticket",
        entity_type="SupportTicket",
        entity_id=str(ticket_id),
        new_values=f"Status: {status}, Priority: {priority}"
    )
    db.add(audit_log)
    db.commit()
    
    return JSONResponse({
        "success": True,
        "message": "Ticket updated successfully"
    })


@router.get("/admin/feedback", response_class=HTMLResponse)
def admin_feedback(request: Request, db: Session = Depends(get_db)):
    """Customer Feedback Management page"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get user activities that might contain feedback
    feedback_activities = db.query(UserActivity).filter(
        UserActivity.activity_type.in_(["feedback", "review", "rating", "complaint"])
    ).order_by(UserActivity.created_at.desc()).all()
    
    return templates.TemplateResponse(
        "admin_feedback.html",
        {
            "request": request,
            "user": user,
            "feedback_activities": feedback_activities,
            "current_product_id": None,
        },
    )


@router.get("/api/admin/feedback/summary")
def api_get_feedback_summary(request: Request, db: Session = Depends(get_db)):
    """Get feedback summary statistics"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    # Count by sentiment from tickets
    sentiment_counts = db.query(
        SupportTicket.sentiment,
        func.count(SupportTicket.id)
    ).group_by(SupportTicket.sentiment).all()
    
    sentiment_data = {s[0]: s[1] for s in sentiment_counts}
    
    return JSONResponse({
        "sentiment": sentiment_data,
        "total_feedback": sum(sentiment_data.values())
    })


# AI ASSISTANT & RECOMMENDATIONS ROUTES
# ───────────────────────────────────────────────────────────────────────────────

@router.get("/admin/chat-ai", response_class=HTMLResponse)
def admin_ai_assistant(request: Request, db: Session = Depends(get_db)):
    """AI Assistant Chat Page for Admins"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Check AI availability
    ai_available = ai_multi_agent_center.llm_service is not None and ai_multi_agent_center.llm_service.is_available()
    
    return templates.TemplateResponse(
        "admin_ai_assistant.html",
        {
            "request": request,
            "user": user,
            "ai_available": ai_available,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/ai-assistant/chat")
def api_ai_assistant_chat(request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """AI Assistant chat endpoint with multi-agent orchestration and local fallback."""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    message = payload.get("message", "")
    if not message:
        return JSONResponse({"error": "Message is required"}, status_code=400)

    try:
        llm_service = ai_multi_agent_center.llm_service
        is_available = llm_service.is_available() if llm_service else False
        if llm_service and is_available:
            context_data = {}
            lowered = message.lower()
            if "inventory" in lowered or "stock" in lowered:
                context_data["inventory"] = ai_multi_agent_center.execute_task("inventory", "warehouse_analytics", {}, db).get("result", {})
            if "sales" in lowered or "revenue" in lowered:
                context_data["retail"] = ai_multi_agent_center.execute_task("retail_analyst", "sales_trend_analysis", {"days": 30}, db).get("result", {})

            system_prompt = f"""You are Cortex Desk, the admin assistant for a smart fashion-retail platform.
Use concise retail operations language. Available context sources: {list(context_data.keys())}.
If data is missing, say what dashboard or action should be checked next."""
            ai_result = llm_service.generate_with_rag(
                query=f"User query: {message}\n\nAvailable context:\n{json.dumps(context_data, indent=2, default=str)[:2000]}",
                system_prompt=system_prompt,
                k=3,
            )
            if ai_result.get("success"):
                return JSONResponse({
                    "success": True,
                    "response": ai_result.get("response", "No response generated."),
                    "ai_available": True,
                    "rag_enhanced": ai_result.get("rag_used", False),
                    "model": ai_result.get("model", "unknown"),
                    "timestamp": datetime.utcnow().isoformat(),
                })

        total_revenue = db.query(func.coalesce(func.sum(Order.total_amount), 0.0)).scalar() or 0.0
        order_count = db.query(Order).count()
        low_stock = db.query(Product).filter(Product.stock <= 15).count()
        response = (
            "Cortex Desk is running in local insight mode because the external AI provider is not available.\n\n"
            f"Current retail snapshot:\n- Orders in database: {order_count}\n"
            f"- Total order value: ₹{total_revenue:,.0f}\n"
            f"- Inventory alerts: {low_stock} products at or below threshold\n\n"
            "You can ask about revenue, orders, inventory, forecasting, or recommendations. "
            "For generative AI answers, configure Azure OpenAI in the backend."
        )
        return JSONResponse({"success": True, "response": response, "ai_available": False, "mode": "local_insight"})

    except Exception as e:
        logger.error(f"AI Assistant error: {e}")
        return JSONResponse({
            "success": True,
            "error": str(e),
            "response": "Cortex Desk could not reach the external AI service, but the admin tools remain available. Try a focused question about orders, inventory, or forecasts."
        })

@router.get("/admin/recommendations", response_class=HTMLResponse)
def admin_recommendations(request: Request, db: Session = Depends(get_db)):
    """AI-Powered Recommendations Dashboard"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        return RedirectResponse(url="/login", status_code=302)
    
    # Get current products for recommendation base
    products = db.query(Product).filter(Product.stock > 0).limit(20).all()
    
    # Check AI availability
    ai_available = ai_multi_agent_center.llm_service is not None and ai_multi_agent_center.llm_service.is_available()
    
    return templates.TemplateResponse(
        "admin_recommendations.html",
        {
            "request": request,
            "user": user,
            "products": products,
            "ai_available": ai_available,
            "current_product_id": None,
        },
    )


@router.post("/api/admin/recommendations/generate")
def api_generate_recommendations(request: Request, payload: dict = Body(...), db: Session = Depends(get_db)):
    """Generate AI-powered recommendations"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    recommendation_type = payload.get("type", "products")
    params = payload.get("params", {})
    
    try:
        recommendations = []
        
        if recommendation_type == "products":
            # Get product performance data
            thirty_days_ago = datetime.utcnow() - timedelta(days=30)
            top_products = db.query(
                Product.id,
                Product.name,
                Product.category,
                Product.price,
                Product.stock,
                func.sum(OrderItem.quantity).label('units_sold'),
                func.sum(OrderItem.quantity * OrderItem.unit_price).label('revenue')
            ).join(OrderItem, Product.id == OrderItem.product_id).join(
                Order, OrderItem.order_id == Order.id
            ).filter(
                Order.created_at >= thirty_days_ago,
                Order.status.in_(['Delivered', 'Shipped'])
            ).group_by(Product.id).order_by(func.sum(OrderItem.quantity).desc()).limit(10).all()
            
            # Get AI insights on top products
            if ai_multi_agent_center.llm_service and ai_multi_agent_center.llm_service.is_available():
                product_data = [
                    {
                        "name": p.name,
                        "category": p.category,
                        "price": float(p.price),
                        "stock": p.stock,
                        "units_sold": p.units_sold,
                        "revenue": float(p.revenue)
                    }
                    for p in top_products
                ]
                
                ai_result = ai_multi_agent_center.llm_service.analyze_data_with_llm(
                    {"top_products": product_data},
                    "product recommendations",
                    "Analyze these top-performing products and recommend similar products to promote, pricing strategies, and inventory adjustments."
                )
                
                ai_insights = ai_result.get("response", "AI insights unavailable")
            else:
                ai_insights = "AI insights unavailable - configure Azure OpenAI or use local insight mode"
            
            recommendations = [
                {
                    "type": "product",
                    "title": p.name,
                    "category": p.category,
                    "price": float(p.price),
                    "stock": p.stock,
                    "performance_score": float(p.revenue) * 0.7 + p.units_sold * 0.3,
                    "action": "Promote" if p.stock > 20 else "Restock & Promote"
                }
                for p in top_products[:5]
            ]
            
        elif recommendation_type == "inventory":
            # Get inventory recommendations
            result = ai_multi_agent_center.execute_task("inventory", "recommend_reorder", params, db)
            recs = result.get("result", {}).get("recommendations", [])
            
            recommendations = [
                {
                    "type": "inventory",
                    "product_id": r["product_id"],
                    "title": r["name"],
                    "action": f"Reorder {r['recommended_quantity']} units",
                    "priority": r["priority"],
                    "reason": f"Current stock: {r['current_stock']}, Reorder point: {r['reorder_point']}"
                }
                for r in recs[:10]
            ]
            
            ai_insights = result.get("result", {}).get("ai_strategy", "AI insights unavailable")
            
        elif recommendation_type == "pricing":
            # Generate pricing recommendations
            products_analysis = db.query(Product).all()
            
            pricing_recs = []
            for product in products_analysis:
                avg_price = db.query(func.avg(OrderItem.unit_price)).filter(
                    OrderItem.product_id == product.id
                ).scalar() or product.price
                
                if avg_price > product.price * 1.1:
                    pricing_recs.append({
                        "type": "pricing",
                        "product_id": product.id,
                        "title": product.name,
                        "action": "Increase Price",
                        "current_price": float(product.price),
                        "suggested_price": round(float(avg_price), 2),
                        "reason": "Selling above current price point"
                    })
            
            recommendations = pricing_recs[:5]
            ai_insights = f"Found {len(pricing_recs)} products with pricing optimization opportunities"
        
        return JSONResponse({
            "success": True,
            "type": recommendation_type,
            "recommendations": recommendations,
            "ai_insights": ai_insights,
            "total": len(recommendations),
            "generated_at": datetime.utcnow().isoformat(),
            "processing_info": {
                "agents_used": ["inventory", "retail_analyst", "ml_insights"] if ai_multi_agent_center.llm_service and ai_multi_agent_center.llm_service.is_available() else ["inventory"],
                "ai_enhanced": ai_multi_agent_center.llm_service is not None and ai_multi_agent_center.llm_service.is_available(),
                "data_source": "real_time_database",
                "cache_used": False
            }
        })
        
    except Exception as e:
        logger.error(f"Recommendations error: {e}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)


@router.get("/api/admin/ai-health")
def api_ai_health_check(request: Request, db: Session = Depends(get_db)):
    """Health check for AI services"""
    user = get_current_user(request, db)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    
    health_status = {
        "timestamp": datetime.utcnow().isoformat(),
        "services": {}
    }
    
    # Check LLM Service
    try:
        llm_service = ai_multi_agent_center.llm_service
        if llm_service:
            health_status["services"]["llm_service"] = {
                "initialized": True,
                "api_key_configured": bool(llm_service.config.azure_api_key),
                "endpoint_configured": bool(llm_service.config.azure_endpoint),
                "deployment": llm_service.config.azure_deployment,
                "model": llm_service.config.azure_deployment,
                "available": llm_service.is_available()
            }
        else:
            health_status["services"]["llm_service"] = {
                "initialized": False,
                "error": "LLM service not initialized"
            }
    except Exception as e:
        health_status["services"]["llm_service"] = {
            "error": str(e)
        }
    
    # Check Vector Store
    try:
        vectorstore = ai_multi_agent_center.llm_service.vectorstore if ai_multi_agent_center.llm_service else None
        health_status["services"]["vectorstore"] = {
            "initialized": vectorstore is not None,
            "available": vectorstore is not None and vectorstore.vectorstore is not None
        }
    except Exception as e:
        health_status["services"]["vectorstore"] = {
            "error": str(e)
        }
    
    # Check Agents
    try:
        agents_status = ai_multi_agent_center.get_agent_status()
        health_status["services"]["agents"] = agents_status
    except Exception as e:
        health_status["services"]["agents"] = {
            "error": str(e)
        }
    
    return JSONResponse(health_status)


def mount_routes(app: FastAPI):
    app.include_router(router)

