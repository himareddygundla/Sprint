from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    app_name: str = "Fashion Hub Store"
    secret_key: str = "change-me-please"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    password_reset_expire_hours: int = 1
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "ai_support_store"
    admin_email: str = "admin@stylehub.com"
    admin_password: str = "Admin@123"
    llm_provider: str = "azure"
    google_api_key: str = ""
    
    # Azure OpenAI Settings
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = Field(default="", validation_alias="AZURE_OPENAI_API_KEY")
    azure_openai_deployment: str = "gpt-4o-mini"
    azure_openai_api_version: str = "2024-02-15-preview"
    azure_openai_embedding_deployment: str = ""
    azure_endpoint: str = ""
    azure_storage_connection_string: str = ""
    azure_subscription_id: str = ""
    azure_resource_group: str = ""
    azure_ml_workspace: str = ""
    azure_keyvault_name: str = ""
    azure_document_intelligence_endpoint: str = ""
    azure_document_intelligence_key: str = ""
    azure_search_endpoint: str = ""
    azure_search_key: str = ""

    # Email Settings
    mail_username: str = ""
    mail_password: str = ""
    mail_from: str = "no-reply@stylehub.local"
    mail_server: str = "localhost"
    mail_port: int = 587
    mail_tls: bool = True

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
