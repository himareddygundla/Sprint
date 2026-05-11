from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database import Base, engine
from app.routes.main import mount_routes
from app.database import SessionLocal
from app.services.seed import seed_data
from app.services.schema import ensure_sqlite_schema
# Import user management models to ensure tables are created
from app.services.user_management_service import Role, UserRole


def create_app() -> FastAPI:
    app = FastAPI(
        title="Fashion Hub",
        description="AI powered Fashion Hub e-commerce platform",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    Base.metadata.create_all(bind=engine)
    ensure_sqlite_schema(engine)
    with SessionLocal() as db:
        seed_data(db)

    app.mount("/static", StaticFiles(directory="app/static"), name="static")

    mount_routes(app)

    return app


app = create_app()
