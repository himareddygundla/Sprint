"""Azure OpenAI service for Smart Retail AI with local insight fallback."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

try:
    from openai import APIConnectionError, AuthenticationError, AzureOpenAI, NotFoundError, RateLimitError
    OPENAI_AVAILABLE = True
except ImportError:
    AzureOpenAI = None
    APIConnectionError = AuthenticationError = NotFoundError = RateLimitError = Exception
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI SDK not installed. Install with: pip install openai")

try:
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
    LANGCHAIN_AVAILABLE = True
except ImportError:
    AzureChatOpenAI = AzureOpenAIEmbeddings = None
    LANGCHAIN_AVAILABLE = False
    logger.warning("LangChain Azure OpenAI integration not installed.")

try:
    from langchain_chroma import Chroma
    import chromadb  # noqa: F401
    CHROMA_AVAILABLE = True
except ImportError:
    try:
        from langchain_community.vectorstores import Chroma
        import chromadb  # noqa: F401
        CHROMA_AVAILABLE = True
    except ImportError:
        Chroma = None
        CHROMA_AVAILABLE = False
        logger.warning("ChromaDB not installed. RAG vector store disabled.")


class LLMConfig:
    """Azure OpenAI configuration loaded from .env via python-dotenv/pydantic-settings."""

    def __init__(self):
        try:
            from app.config import settings
            self.provider = "azure"
            self.azure_endpoint = settings.azure_openai_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT", "")
            self.azure_api_key = settings.azure_openai_api_key or os.getenv("AZURE_OPENAI_API_KEY", "")
            self.azure_deployment = settings.azure_openai_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
            self.azure_api_version = settings.azure_openai_api_version or os.getenv(
                "AZURE_OPENAI_API_VERSION", "2024-02-15-preview"
            )
            self.embedding_deployment = settings.azure_openai_embedding_deployment or os.getenv(
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""
            )
        except ImportError:
            self.provider = "azure"
            self.azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
            self.azure_api_key = os.getenv("AZURE_OPENAI_API_KEY", "")
            self.azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
            self.azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
            self.embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "")

        self.model = self.azure_deployment
        self.embedding_model = self.embedding_deployment or self.azure_deployment
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", "2000"))

    @property
    def configured(self) -> bool:
        return bool(self.azure_api_key and self.azure_endpoint and self.azure_deployment)

    def missing_fields(self) -> List[str]:
        missing = []
        if not self.azure_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.azure_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_deployment:
            missing.append("AZURE_OPENAI_DEPLOYMENT")
        return missing


class VectorStore:
    """Optional Chroma vector store backed by Azure OpenAI embeddings."""

    def __init__(self, collection_name: str = "agent_knowledge"):
        self.collection_name = collection_name
        self.embeddings = None
        self.vectorstore = None
        self.config = LLMConfig()

        if not (CHROMA_AVAILABLE and LANGCHAIN_AVAILABLE and self.config.configured):
            return

        try:
            self.embeddings = AzureOpenAIEmbeddings(
                api_key=self.config.azure_api_key,
                azure_endpoint=self.config.azure_endpoint,
                api_version=self.config.azure_api_version,
                azure_deployment=self.config.embedding_model,
            )
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory="./chroma_db",
            )
            logger.info("Vector store initialized: %s", collection_name)
        except Exception as exc:
            logger.warning("Vector store disabled: %s", self._friendly_error(exc))
            self.embeddings = None
            self.vectorstore = None

    def add_documents(self, documents: List[str], metadatas: List[Dict] | None = None) -> bool:
        if not self.vectorstore:
            return False
        try:
            ids = [f"doc_{i}_{datetime.now().timestamp()}" for i in range(len(documents))]
            self.vectorstore.add_texts(texts=documents, metadatas=metadatas or [{}] * len(documents), ids=ids)
            return True
        except Exception as exc:
            logger.warning("Failed to add vector documents: %s", self._friendly_error(exc))
            return False

    def similarity_search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self.vectorstore:
            return []
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            return [
                {"content": doc.page_content, "metadata": doc.metadata, "score": float(score)}
                for doc, score in results
            ]
        except Exception as exc:
            logger.warning("Vector search failed: %s", self._friendly_error(exc))
            return []

    def get_relevant_context(self, query: str, k: int = 3) -> str:
        results = self.similarity_search(query, k=k)
        return "\n\n".join(f"[Document {i}]\n{result['content']}" for i, result in enumerate(results, 1))

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        return getattr(exc, "message", str(exc))


class LLMService:
    """Service for Azure OpenAI chat completions and RAG-assisted responses."""

    def __init__(self):
        self.config = LLMConfig()
        self.client = None
        self.llm = None
        self.vectorstore = VectorStore()

        if not OPENAI_AVAILABLE:
            logger.warning("Azure OpenAI unavailable because the openai package is missing.")
            return
        if not self.config.configured:
            logger.warning("Azure OpenAI not configured. Missing: %s", ", ".join(self.config.missing_fields()))
            return

        try:
            self.client = AzureOpenAI(
                api_key=self.config.azure_api_key,
                azure_endpoint=self.config.azure_endpoint,
                api_version=self.config.azure_api_version,
                timeout=20.0,
                max_retries=2,
            )
            logger.info("Azure OpenAI client initialized for deployment %s", self.config.azure_deployment)
        except Exception as exc:
            logger.error("Failed to initialize Azure OpenAI client: %s", self._classify_error(exc)["error"])
            self.client = None

        if LANGCHAIN_AVAILABLE:
            try:
                self.llm = AzureChatOpenAI(
                    api_key=self.config.azure_api_key,
                    azure_endpoint=self.config.azure_endpoint,
                    api_version=self.config.azure_api_version,
                    azure_deployment=self.config.azure_deployment,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
            except Exception as exc:
                logger.warning("LangChain Azure chat wrapper disabled: %s", self._classify_error(exc)["error"])
                self.llm = None

    def is_available(self) -> bool:
        return self.client is not None

    def local_insight_response(self, reason: str) -> Dict[str, Any]:
        return {
            "success": False,
            "error": reason,
            "error_type": "local_insight_fallback",
            "response": None,
            "provider": "local_insight",
            "model": None,
            "fallback_available": True,
        }

    def generate_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        context: str | None = None,
        temperature: float | None = None,
    ) -> Dict[str, Any]:
        if not self.is_available():
            missing = ", ".join(self.config.missing_fields())
            reason = f"Azure OpenAI is unavailable. Missing configuration: {missing}" if missing else "Azure OpenAI is unavailable."
            return self.local_insight_response(reason)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        user_content = f"Use the following context to answer:\n\n{context}\n\nQuestion: {prompt}" if context else prompt
        messages.append({"role": "user", "content": user_content})

        try:
            response = self.client.chat.completions.create(
                model=self.config.azure_deployment,
                messages=messages,
                temperature=self.config.temperature if temperature is None else temperature,
                max_tokens=self.config.max_tokens,
            )
            return {
                "success": True,
                "response": response.choices[0].message.content,
                "model": self.config.azure_deployment,
                "provider": "azure_openai",
                "tokens_used": response.usage.total_tokens if response.usage else None,
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as exc:
            error = self._classify_error(exc)
            logger.error("Azure OpenAI generation failed: %s", error["error"])
            return {**error, "success": False, "response": None, "provider": "local_insight", "fallback_available": True}

    def generate_with_rag(
        self,
        query: str,
        system_prompt: str | None = None,
        collection_name: str | None = None,
        k: int = 3,
    ) -> Dict[str, Any]:
        context = self.vectorstore.get_relevant_context(query, k=k)
        result = self.generate_response(query, system_prompt, context)
        result["rag_used"] = bool(context)
        result["context_retrieved"] = context[:500] + "..." if len(context) > 500 else context
        return result

    def analyze_data_with_llm(self, data: Dict[str, Any], analysis_type: str, question: str | None = None) -> Dict[str, Any]:
        system_prompt = f"""You are an expert retail data analyst specializing in {analysis_type}.
Analyze the provided data and return specific, quantitative, actionable recommendations."""
        data_json = json.dumps(data, indent=2, default=str)
        prompt = f"""Analyze the following {analysis_type} data:

```json
{data_json}
```

{question or 'Provide key insights, trends, anomalies, and actionable recommendations.'}

Format your response as:
1. Key Insights
2. Trends & Patterns
3. Anomalies & Risks
4. Actionable Recommendations
5. Forecast/Prediction, if applicable"""
        return self.generate_response(prompt, system_prompt)

    def create_structured_output(
        self,
        prompt: str,
        output_schema: Dict[str, Any],
        system_prompt: str | None = None,
    ) -> Dict[str, Any]:
        schema_desc = json.dumps(output_schema, indent=2)
        structured_system = system_prompt or "You are a helpful assistant that responds only in valid JSON."
        structured_system += f"\n\nRespond ONLY with a valid JSON object matching this schema:\n{schema_desc}"
        result = self.generate_response(prompt, structured_system)

        if result.get("success"):
            try:
                response_text = result["response"]
                if "```json" in response_text:
                    json_str = response_text.split("```json", 1)[1].split("```", 1)[0].strip()
                elif "```" in response_text:
                    json_str = response_text.split("```", 1)[1].split("```", 1)[0].strip()
                else:
                    json_str = response_text.strip()
                result["structured_output"] = json.loads(json_str)
            except Exception as exc:
                logger.warning("Failed to parse structured output: %s", exc)
                result["structured_output"] = None
        return result

    def _classify_error(self, exc: Exception) -> Dict[str, str]:
        text = str(exc)
        lowered = text.lower()
        if isinstance(exc, AuthenticationError) or "401" in text or "authentication" in lowered or "unauthorized" in lowered:
            return {"error": "Invalid Azure OpenAI API key. Check AZURE_OPENAI_API_KEY.", "error_type": "authentication"}
        if isinstance(exc, NotFoundError) or "404" in text or "deployment" in lowered and "not" in lowered:
            return {"error": "Invalid Azure OpenAI deployment name. Check AZURE_OPENAI_DEPLOYMENT.", "error_type": "deployment_not_found"}
        if isinstance(exc, RateLimitError) or "429" in text or "quota" in lowered or "rate limit" in lowered:
            return {"error": "Azure OpenAI quota or rate limit reached.", "error_type": "quota_or_rate_limit"}
        if isinstance(exc, APIConnectionError) or "timeout" in lowered or "connection" in lowered or "dns" in lowered:
            return {"error": "Could not connect to Azure OpenAI. Check AZURE_OPENAI_ENDPOINT and network access.", "error_type": "connection"}
        if not self.config.azure_endpoint:
            return {"error": "Missing Azure OpenAI endpoint. Set AZURE_OPENAI_ENDPOINT.", "error_type": "missing_endpoint"}
        return {"error": text, "error_type": "azure_openai_error"}


llm_service = LLMService()
vectorstore = VectorStore()
