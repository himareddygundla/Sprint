from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List


class AIServiceManagementService:
    """Local AI service monitoring data for the existing admin dashboard."""

    def __init__(self):
        self.services = {
            "azure_openai": {
                "name": "Azure OpenAI",
                "icon": "AI",
                "endpoint": "AZURE_OPENAI_ENDPOINT",
                "metrics": ["tokens_used", "requests", "latency"],
            },
            "document_search": {
                "name": "Document Search",
                "icon": "Search",
                "endpoint": "local-search",
                "metrics": ["queries", "index_size", "documents"],
            },
            "file_storage": {
                "name": "Local File Storage",
                "icon": "Files",
                "endpoint": "data",
                "metrics": ["storage_used", "transactions", "bandwidth"],
            },
            "knowledge_concierge": {
                "name": "Knowledge Concierge",
                "icon": "Docs",
                "endpoint": "rag",
                "metrics": ["pages_processed", "documents", "errors"],
            },
            "ml_services": {
                "name": "Internal ML Services",
                "icon": "ML",
                "endpoint": "ml",
                "metrics": ["predictions", "latency", "errors"],
            },
        }
        self.activity_logs = []
        self._load_activity_logs()

    def _load_activity_logs(self):
        """Load simulated service logs."""
        self.activity_logs = [
            {
                "timestamp": (datetime.utcnow() - timedelta(hours=2)).isoformat(),
                "service": "azure_openai",
                "action": "configuration_check",
                "status": "success",
                "version": "azure-deployment",
                "message": "Azure OpenAI deployment configuration verified",
            },
            {
                "timestamp": (datetime.utcnow() - timedelta(hours=5)).isoformat(),
                "service": "document_search",
                "action": "index_update",
                "status": "success",
                "version": "2023-11-01",
                "message": "Search index rebuilt with 1,240 documents",
            },
            {
                "timestamp": (datetime.utcnow() - timedelta(hours=8)).isoformat(),
                "service": "file_storage",
                "action": "sync",
                "status": "success",
                "version": "N/A",
                "message": "Local storage sync completed - 450MB transferred",
            },
            {
                "timestamp": (datetime.utcnow() - timedelta(hours=12)).isoformat(),
                "service": "knowledge_concierge",
                "action": "pipeline_run",
                "status": "warning",
                "version": "3.1.0",
                "message": "Document pipeline completed with warnings - 2 models pending",
            },
            {
                "timestamp": (datetime.utcnow() - timedelta(days=1)).isoformat(),
                "service": "ml_services",
                "action": "model_refresh",
                "status": "success",
                "version": "1.2.3",
                "message": "Internal ML service updated - demand forecasting model",
            },
        ]

    def get_service_status(self) -> Dict[str, Any]:
        """Get status of AI services."""
        status = {}
        for service_id, service_info in self.services.items():
            status[service_id] = {
                "id": service_id,
                "name": service_info["name"],
                "icon": service_info["icon"],
                "status": "healthy",
                "uptime": "99.9%",
                "last_checked": datetime.utcnow().isoformat(),
                "endpoint": service_info["endpoint"],
                "region": "local",
                "version": "latest",
            }

        return {
            "services": status,
            "overall_status": "healthy",
            "total_services": len(status),
            "healthy_count": len([s for s in status.values() if s["status"] == "healthy"]),
            "last_updated": datetime.utcnow().isoformat(),
        }

    def get_service_metrics(self, service_id: str = None, hours: int = 24) -> Dict[str, Any]:
        """Get usage metrics for AI services."""
        metrics = {}

        if not service_id or service_id == "azure_openai":
            metrics["azure_openai"] = {
                "tokens_used": 154230,
                "requests": 3421,
                "avg_latency_ms": 245,
                "errors": 12,
                "cost_usd": 12.45,
                "trend": [12000, 13500, 14200, 15800, 16200, 15400, 14900],
                "models": {
                    "gpt-4o": {"requests": 2100, "tokens": 98000},
                    "gpt-4o-mini": {"requests": 1321, "tokens": 56230},
                },
            }

        if not service_id or service_id == "document_search":
            metrics["document_search"] = {
                "queries": 8934,
                "avg_latency_ms": 45,
                "index_size_mb": 256,
                "documents": 1240,
                "trend": [320, 380, 420, 390, 410, 450, 398],
                "top_searches": [
                    {"query": "return policy", "count": 234},
                    {"query": "order status", "count": 189},
                    {"query": "shipping", "count": 156},
                ],
            }

        if not service_id or service_id == "file_storage":
            metrics["file_storage"] = {
                "storage_used_gb": 12.4,
                "transactions": 45600,
                "bandwidth_gb": 3.2,
                "containers": 8,
                "files": 1240,
                "tier": "local",
                "cost_usd": 0.0,
            }

        if not service_id or service_id == "knowledge_concierge":
            metrics["knowledge_concierge"] = {
                "pages_processed": 3420,
                "documents": 156,
                "success_rate": 98.5,
                "errors": 23,
                "avg_processing_time_s": 3.4,
                "models_used": {
                    "text-embedding-3-small": {"count": 156, "pages": 3420},
                    "gpt-4o-mini": {"count": 67, "pages": 134},
                },
            }

        if not service_id or service_id == "ml_services":
            metrics["ml_services"] = {
                "predictions": 15230,
                "avg_latency_ms": 120,
                "success_rate": 99.2,
                "endpoints": 3,
                "models": [
                    {"name": "demand-forecast", "version": "1.2.0", "calls": 8934},
                    {"name": "anomaly-detection", "version": "2.1.0", "calls": 4200},
                    {"name": "recommendations", "version": "1.0.5", "calls": 2096},
                ],
            }

        return {
            "metrics": metrics,
            "period_hours": hours,
            "generated_at": datetime.utcnow().isoformat(),
        }

    def get_activity_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get service logs."""
        return sorted(self.activity_logs, key=lambda x: x["timestamp"], reverse=True)[:limit]

    def get_model_endpoints(self) -> List[Dict[str, Any]]:
        """Get internal model endpoints."""
        endpoint = "/api/admin/agents/execute"
        return [
            {
                "name": "demand-forecast",
                "url": endpoint,
                "version": "1.2.0",
                "status": "healthy",
                "latency_ms": 120,
                "calls_per_min": 45,
                "last_deployed": (datetime.utcnow() - timedelta(days=1)).isoformat(),
            },
            {
                "name": "anomaly-detection",
                "url": endpoint,
                "version": "2.1.0",
                "status": "healthy",
                "latency_ms": 85,
                "calls_per_min": 32,
                "last_deployed": (datetime.utcnow() - timedelta(days=2)).isoformat(),
            },
            {
                "name": "product-recommendations",
                "url": endpoint,
                "version": "1.0.5",
                "status": "healthy",
                "latency_ms": 65,
                "calls_per_min": 128,
                "last_deployed": (datetime.utcnow() - timedelta(hours=12)).isoformat(),
            },
        ]

    def get_storage_usage(self) -> Dict[str, Any]:
        """Get storage usage breakdown."""
        return {
            "total_storage_gb": 12.4,
            "breakdown": [
                {"type": "Product Images", "size_gb": 4.2, "files": 450},
                {"type": "Documents", "size_gb": 2.8, "files": 156},
                {"type": "User Uploads", "size_gb": 1.9, "files": 234},
                {"type": "Backups", "size_gb": 2.1, "files": 89},
                {"type": "Logs", "size_gb": 1.4, "files": 312},
            ],
            "monthly_cost_usd": 0.0,
            "tier": "local",
            "replication": "local",
            "last_backup": (datetime.utcnow() - timedelta(hours=6)).isoformat(),
        }

    def get_cost_summary(self) -> Dict[str, Any]:
        """Get AI service cost summary."""
        return {
            "current_month_usd": 32.50,
            "previous_month_usd": 29.10,
            "trend": "+12%",
            "breakdown": [
                {"service": "Azure OpenAI", "cost": 32.50, "percentage": 100},
                {"service": "Document Search", "cost": 0.0, "percentage": 0},
                {"service": "Local File Storage", "cost": 0.0, "percentage": 0},
                {"service": "Knowledge Concierge", "cost": 0.0, "percentage": 0},
                {"service": "Internal ML Services", "cost": 0.0, "percentage": 0},
            ],
            "forecast_next_month": 35.00,
            "budget_alert_threshold": 100,
        }

    def get_comprehensive_dashboard(self) -> Dict[str, Any]:
        """Get comprehensive AI service dashboard."""
        return {
            "service_status": self.get_service_status(),
            "metrics": self.get_service_metrics(),
            "activity_logs": self.get_activity_logs(20),
            "model_endpoints": self.get_model_endpoints(),
            "storage_usage": self.get_storage_usage(),
            "cost_summary": self.get_cost_summary(),
        }


ai_services_management_service = AIServiceManagementService()
