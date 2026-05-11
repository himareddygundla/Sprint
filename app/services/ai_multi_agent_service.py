"""AI-Powered Multi-Agent System with LLM Integration, RAG, and Orchestration"""
from __future__ import annotations

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable
from enum import Enum
from dataclasses import dataclass, field
from sqlalchemy.orm import Session
from sqlalchemy import func
import uuid

from app.models import Order, OrderItem, Product, SupportTicket, User

# Import LLM service
try:
    from app.services.llm_service import llm_service, vectorstore, LLMService
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    logging.warning("LLM service not available")

# Configure logging
logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


@dataclass
class AgentMessage:
    """Message for inter-agent communication (MCP-like protocol)"""
    from_agent: str
    to_agent: str
    message_type: str  # "query", "response", "task", "broadcast"
    content: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.utcnow)
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class AgentTask:
    """Task for agents to execute"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str = ""
    task_type: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued, processing, completed, failed
    result: Any = None
    error: str = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: datetime = None
    rag_context: str = None
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "agent_name": self.agent_name,
            "task_type": self.task_type,
            "params": self.params,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "rag_enhanced": self.rag_context is not None,
            "timeline": self.timeline,
        }


class BaseAIAgent:
    """Base class for AI-powered agents"""
    
    def __init__(self, name: str, description: str, system_prompt: str):
        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.status = AgentStatus.IDLE
        self.last_activity = datetime.utcnow()
        self.tasks_completed = 0
        self.tasks_failed = 0
        self.health_score = 100
        self.llm_service = llm_service if AI_AVAILABLE else None
        self.message_queue: List[AgentMessage] = []
        self.knowledge_base: List[str] = []
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "status": self.status.value,
            "last_activity": self.last_activity.isoformat(),
            "tasks_completed": self.tasks_completed,
            "tasks_failed": self.tasks_failed,
            "health_score": self.health_score,
            "ai_available": self.llm_service is not None and self.llm_service.is_available(),
            "pending_messages": len(self.message_queue)
        }
    
    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        """Execute task - to be overridden by subclasses"""
        raise NotImplementedError
    
    def send_message(self, to_agent: str, message_type: str, content: Dict[str, Any]) -> AgentMessage:
        """Send message to another agent (MCP protocol)"""
        message = AgentMessage(
            from_agent=self.name,
            to_agent=to_agent,
            message_type=message_type,
            content=content
        )
        return message
    
    def receive_message(self, message: AgentMessage) -> None:
        """Receive message from another agent"""
        self.message_queue.append(message)
        logger.info(f"{self.name} received message from {message.from_agent}: {message.message_type}")
    
    def process_messages(self) -> List[Dict[str, Any]]:
        """Process pending messages"""
        processed = []
        for msg in self.message_queue:
            processed.append({
                "from": msg.from_agent,
                "type": msg.message_type,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat()
            })
        self.message_queue.clear()
        return processed
    
    def enhance_with_rag(self, query: str, task: AgentTask) -> str:
        """Enhance task with RAG context"""
        if self.llm_service and self.llm_service.vectorstore:
            context = self.llm_service.vectorstore.get_relevant_context(query, k=3)
            task.rag_context = context
            return context
        return ""
    
    def analyze_with_llm(self, data: Dict[str, Any], question: str = None) -> Dict[str, Any]:
        """Analyze data using LLM"""
        if not self.llm_service or not self.llm_service.is_available():
            return {
                "success": False,
                "error": "LLM service not available",
                "insights": "AI analysis unavailable - using rule-based fallback"
            }
        
        analysis_type = self.name.replace(" Agent", "").lower()
        return self.llm_service.analyze_data_with_llm(data, analysis_type, question)


class AIInventoryAgent(BaseAIAgent):
    """AI-powered Inventory Management Agent with LLM insights"""
    
    def __init__(self):
        super().__init__(
            name="Stock Sentinel Agent",
            description="Fashion-retail stock guardian that tracks risk, replenishment timing, and warehouse exposure",
            system_prompt="""You are Stock Sentinel, a fashion-retail inventory guardian.
Your job is to protect availability without creating dead stock. Read inventory like an operations lead:
watch sell-through velocity, stockout windows, replenishment timing, and category-level exposure.

When analyzing data:
1. Flag products that need action now, soon, or can safely wait
2. Translate sales velocity into stockout windows and reorder pressure
3. Separate genuine demand spikes from slow-moving inventory traps
4. Recommend replenishment moves with priority, rationale, and numbers
5. Consider lead time, safety stock, category mix, and fashion seasonality

Keep the tone practical and boardroom-ready. Use specific quantities, dates or time windows,
and confidence language wherever the data supports it."""
        )
    
    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        task_handlers = {
            "predict_shortages": self.predict_shortages,
            "recommend_reorder": self.recommend_reorder,
            "detect_anomalies": self.detect_inventory_anomalies,
            "warehouse_analytics": self.get_warehouse_analytics,
            "ai_inventory_analysis": self.ai_inventory_analysis
        }
        
        handler = task_handlers.get(task.task_type)
        if handler:
            return handler(db, task.params, task)
        return {"error": f"Unknown task type: {task.task_type}"}
    
    def predict_shortages(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Predict inventory shortages with AI insights"""
        days_ahead = params.get("days_ahead", 14)
        threshold = params.get("threshold", 10)
        
        # Get data from database
        products = db.query(Product).all()
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        
        predictions = []
        for product in products:
            sales = db.query(func.sum(OrderItem.quantity)).join(Order).filter(
                OrderItem.product_id == product.id,
                Order.created_at >= thirty_days_ago,
                Order.status.in_(['Delivered', 'Shipped'])
            ).scalar() or 0
            
            avg_daily_sales = sales / 30
            days_until_stockout = product.stock / avg_daily_sales if avg_daily_sales > 0 else float('inf')
            
            if days_until_stockout <= days_ahead and product.stock < threshold:
                predictions.append({
                    "product_id": product.id,
                    "name": product.name,
                    "current_stock": product.stock,
                    "avg_daily_sales": round(avg_daily_sales, 2),
                    "predicted_stockout_days": round(days_until_stockout, 1),
                    "urgency": "high" if days_until_stockout <= 7 else "medium"
                })
        
        # Get AI insights
        if predictions and self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(
                {"predictions": predictions, "days_ahead": days_ahead},
                "Analyze these shortage predictions and provide strategic recommendations"
            )
            ai_insights = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_insights = "No critical shortages detected or AI unavailable"
        
        return {
            "predictions": predictions,
            "total_at_risk": len(predictions),
            "ai_insights": ai_insights,
            "generated_at": datetime.utcnow().isoformat()
        }
    
    def recommend_reorder(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered reorder recommendations"""
        product_id = params.get("product_id")
        lead_time_days = params.get("lead_time_days", 7)
        safety_stock_days = params.get("safety_stock_days", 7)
        
        if product_id:
            product = db.query(Product).filter(Product.id == product_id).first()
            products = [product] if product else []
        else:
            products = db.query(Product).all()
        
        recommendations = []
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        
        for product in products:
            sales = db.query(func.sum(OrderItem.quantity)).join(Order).filter(
                OrderItem.product_id == product.id,
                Order.created_at >= thirty_days_ago,
                Order.status.in_(['Delivered', 'Shipped'])
            ).scalar() or 0
            
            avg_daily_demand = sales / 30
            lead_time_demand = avg_daily_demand * lead_time_days
            safety_stock = avg_daily_demand * safety_stock_days
            reorder_point = lead_time_demand + safety_stock
            reorder_quantity = max(0, reorder_point - product.stock)
            
            if reorder_quantity > 0 or product.stock < reorder_point * 0.5:
                recommendations.append({
                    "product_id": product.id,
                    "name": product.name,
                    "current_stock": product.stock,
                    "reorder_point": round(reorder_point, 0),
                    "recommended_quantity": round(max(reorder_quantity, avg_daily_demand * 30), 0),
                    "lead_time_demand": round(lead_time_demand, 2),
                    "safety_stock": round(safety_stock, 2),
                    "priority": "high" if product.stock < safety_stock else "medium"
                })
        
        # AI analysis
        if recommendations and self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(
                {"recommendations": recommendations},
                "Analyze these reorder recommendations and optimize the ordering strategy"
            )
            ai_strategy = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_strategy = "No reorder recommendations needed or AI unavailable"
        
        return {
            "recommendations": recommendations,
            "total_recommendations": len(recommendations),
            "ai_strategy": ai_strategy,
            "parameters": {"lead_time_days": lead_time_days, "safety_stock_days": safety_stock_days},
            "generated_at": datetime.utcnow().isoformat()
        }
    
    def detect_inventory_anomalies(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Detect inventory anomalies with AI"""
        anomalies = []
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        
        products = db.query(Product).all()
        
        for product in products:
            daily_sales = db.query(
                func.date(Order.created_at).label('date'),
                func.sum(OrderItem.quantity).label('quantity')
            ).join(OrderItem).filter(
                OrderItem.product_id == product.id,
                Order.created_at >= thirty_days_ago,
                Order.status.in_(['Delivered', 'Shipped'])
            ).group_by(func.date(Order.created_at)).all()
            
            if len(daily_sales) >= 7:
                quantities = [s.quantity for s in daily_sales]
                avg_quantity = sum(quantities) / len(quantities)
                recent_avg = sum(quantities[-7:]) / 7
                
                if recent_avg > avg_quantity * 3 and product.stock < recent_avg * 7:
                    anomalies.append({
                        "type": "demand_spike",
                        "product_id": product.id,
                        "name": product.name,
                        "current_stock": product.stock,
                        "recent_avg_daily_sales": round(recent_avg, 2),
                        "overall_avg_daily_sales": round(avg_quantity, 2),
                        "severity": "high"
                    })
        
        # AI anomaly analysis
        if anomalies and self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(
                {"anomalies": anomalies},
                "Analyze these inventory anomalies and provide root cause analysis"
            )
            ai_analysis = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_analysis = "No anomalies detected or AI unavailable"
        
        return {
            "anomalies": anomalies,
            "total_anomalies": len(anomalies),
            "ai_analysis": ai_analysis,
            "generated_at": datetime.utcnow().isoformat()
        }
    
    def get_warehouse_analytics(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Comprehensive warehouse analytics"""
        total_value = db.query(func.sum(Product.price * Product.stock)).scalar() or 0
        
        category_data = db.query(
            Product.category,
            func.sum(Product.stock).label('total_stock'),
            func.sum(Product.price * Product.stock).label('total_value'),
            func.count(Product.id).label('product_count')
        ).group_by(Product.category).all()
        
        low_stock = db.query(Product).filter(Product.stock < 10).count()
        out_of_stock = db.query(Product).filter(Product.stock == 0).count()
        
        analytics_data = {
            "total_inventory_value": round(total_value, 2),
            "total_products": db.query(Product).count(),
            "low_stock_count": low_stock,
            "out_of_stock_count": out_of_stock,
            "categories": [
                {
                    "category": cat.category,
                    "total_stock": cat.total_stock,
                    "total_value": round(cat.total_value, 2),
                    "product_count": cat.product_count
                }
                for cat in category_data
            ]
        }
        
        # AI insights
        if self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(
                analytics_data,
                "Analyze warehouse analytics and provide optimization recommendations"
            )
            ai_insights = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_insights = "AI insights unavailable"
        
        analytics_data["ai_insights"] = ai_insights
        analytics_data["generated_at"] = datetime.utcnow().isoformat()
        
        return analytics_data
    
    def ai_inventory_analysis(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Pure AI-driven inventory analysis"""
        # Gather comprehensive inventory data
        total_products = db.query(Product).count()
        low_stock = db.query(Product).filter(Product.stock < 10).count()
        out_of_stock = db.query(Product).filter(Product.stock == 0).count()
        total_value = db.query(func.sum(Product.price * Product.stock)).scalar() or 0
        
        data = {
            "total_products": total_products,
            "low_stock": low_stock,
            "out_of_stock": out_of_stock,
            "total_inventory_value": total_value,
            "analysis_date": datetime.utcnow().isoformat()
        }
        
        # Enhance with RAG
        context = self.enhance_with_rag("inventory optimization best practices", task)
        
        # Generate AI analysis
        if self.llm_service and self.llm_service.is_available():
            result = self.llm_service.generate_with_rag(
                query=f"Analyze inventory status: {json.dumps(data)}",
                system_prompt=self.system_prompt,
                k=3
            )
            
            return {
                "analysis": result.get("response", "Analysis unavailable"),
                "rag_enhanced": result.get("rag_used", False),
                "model_used": result.get("model", "unknown"),
                "data": data
            }
        
        return {"error": "LLM service not available", "data": data}


class AIRetailAnalystAgent(BaseAIAgent):
    """AI-powered Retail Analysis Agent"""
    
    def __init__(self):
        super().__init__(
            name="Trend Cartographer Agent",
            description="Maps sales movement, customer segments, product momentum, and category opportunities",
            system_prompt="""You are Trend Cartographer, a retail strategy analyst for a fashion commerce team.
Your job is to map where demand is moving and explain what the business should do next.

When analyzing retail data:
1. Identify revenue, order, and category movement across the selected window
2. Read customer segments as audiences with different offers and risks
3. Separate hero products, emerging winners, and slow movers
4. Find buying-pattern signals that can guide merchandising and campaigns
5. Convert every major observation into a clear business action

Support conclusions with data, avoid generic advice, and call out confidence or data gaps."""
        )
    
    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        task_handlers = {
            "sales_trend_analysis": self.analyze_sales_trends,
            "customer_segmentation": self.analyze_customer_segments,
            "product_performance": self.analyze_product_performance,
            "ai_retail_insights": self.ai_retail_insights
        }
        
        handler = task_handlers.get(task.task_type)
        if handler:
            return handler(db, task.params, task)
        return {"error": f"Unknown task type: {task.task_type}"}
    
    def analyze_sales_trends(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Analyze sales trends with AI insights"""
        days = params.get("days", 30)
        start_date = datetime.utcnow() - timedelta(days=days)
        
        # Gather data
        daily_sales = db.query(
            func.date(Order.created_at).label('date'),
            func.sum(Order.total_amount).label('revenue'),
            func.count(Order.id).label('orders')
        ).filter(
            Order.created_at >= start_date,
            Order.status.in_(['Delivered', 'Shipped'])
        ).group_by(func.date(Order.created_at)).all()
        
        category_sales = db.query(
            Product.category,
            func.sum(OrderItem.quantity).label('units_sold'),
            func.sum(OrderItem.quantity * OrderItem.unit_price).label('revenue')
        ).join(OrderItem).join(Order).filter(
            Order.created_at >= start_date,
            Order.status.in_(['Delivered', 'Shipped'])
        ).group_by(Product.category).all()
        
        data = {
            "period": f"Last {days} days",
            "daily_trends": [{"date": str(s.date), "revenue": float(s.revenue), "orders": s.orders} for s in daily_sales],
            "category_performance": [{"category": c.category, "units_sold": c.units_sold, "revenue": float(c.revenue)} for c in category_sales]
        }
        
        # AI analysis
        if self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(data, "Analyze sales trends and identify patterns")
            ai_insights = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_insights = "AI insights unavailable"
        
        data["ai_insights"] = ai_insights
        data["generated_at"] = datetime.utcnow().isoformat()
        
        return data
    
    def analyze_customer_segments(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered customer segmentation"""
        try:
            from app.services.customer_segmentation_service import customer_segmentation_service
            segments = customer_segmentation_service.get_all_customer_segments(db)
            
            insights = []
            for segment, count in segments.items():
                if count > 0:
                    insights.append({
                        "segment": segment,
                        "count": count,
                        "recommendations": customer_segmentation_service.get_segment_recommendations(segment)
                    })
            
            data = {
                "segments": segments,
                "insights": insights,
                "total_customers": sum(segments.values())
            }
            
            # AI analysis
            if self.llm_service and self.llm_service.is_available():
                ai_result = self.analyze_with_llm(data, "Analyze customer segments and provide targeted strategies")
                ai_strategy = ai_result.get("response", "AI analysis unavailable")
            else:
                ai_strategy = "AI insights unavailable"
            
            data["ai_strategy"] = ai_strategy
            data["generated_at"] = datetime.utcnow().isoformat()
            
            return data
        except Exception as e:
            return {"error": str(e)}
    
    def analyze_product_performance(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Analyze product performance with AI"""
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        
        top_products = db.query(
            Product.id,
            Product.name,
            Product.category,
            func.sum(OrderItem.quantity).label('units_sold'),
            func.sum(OrderItem.quantity * OrderItem.unit_price).label('revenue'),
            Product.stock
        ).join(OrderItem).join(Order).filter(
            Order.created_at >= thirty_days_ago,
            Order.status.in_(['Delivered', 'Shipped'])
        ).group_by(Product.id).order_by(func.sum(OrderItem.quantity).desc()).limit(10).all()
        
        data = {
            "top_performers": [
                {
                    "product_id": p.id,
                    "name": p.name,
                    "category": p.category,
                    "units_sold": p.units_sold,
                    "revenue": float(p.revenue),
                    "stock": p.stock
                }
                for p in top_products
            ]
        }
        
        # AI analysis
        if self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(data, "Analyze product performance and identify opportunities")
            ai_insights = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_insights = "AI insights unavailable"
        
        data["ai_insights"] = ai_insights
        data["generated_at"] = datetime.utcnow().isoformat()
        
        return data
    
    def ai_retail_insights(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Generate comprehensive AI retail insights"""
        # Enhance with RAG
        context = self.enhance_with_rag("retail analytics best practices", task)
        
        # Gather comprehensive retail data
        total_revenue = db.query(func.sum(Order.total_amount)).filter(
            Order.created_at >= datetime.utcnow() - timedelta(days=30),
            Order.status.in_(['Delivered', 'Shipped'])
        ).scalar() or 0
        
        total_orders = db.query(Order).filter(
            Order.created_at >= datetime.utcnow() - timedelta(days=30),
            Order.status.in_(['Delivered', 'Shipped'])
        ).count()
        
        data = {
            "last_30_days_revenue": float(total_revenue),
            "last_30_days_orders": total_orders,
            "avg_order_value": float(total_revenue) / total_orders if total_orders > 0 else 0
        }
        
        if self.llm_service and self.llm_service.is_available():
            result = self.llm_service.generate_with_rag(
                query=f"Provide strategic retail insights for: {json.dumps(data)}",
                system_prompt=self.system_prompt,
                k=3
            )
            
            return {
                "insights": result.get("response", "Insights unavailable"),
                "rag_enhanced": result.get("rag_used", False),
                "model_used": result.get("model", "unknown"),
                "data": data
            }
        
        return {"error": "LLM service not available", "data": data}


class AIMLInsightsAgent(BaseAIAgent):
    """Forecast Forge predictive analytics agent"""
    
    def __init__(self):
        super().__init__(
            name="Forecast Forge Agent",
            description="Prediction studio for revenue outlooks, demand forecasts, churn risk, and model-backed decisions",
            system_prompt="""You are Forecast Forge, a predictive analytics agent for a smart fashion-retail platform.
Your job is to turn historical signals into decision-ready forecasts and risk views.

When generating insights:
1. Use baseline statistics and available ML services before giving recommendations
2. Show forecast horizons, assumptions, and uncertainty in plain language
3. Explain which signals are driving the prediction
4. Highlight anomalies or risks that would change the forecast
5. End with actions the retail team can take this week

Do not sound like a generic ML demo. Be specific, commercially useful, and transparent about confidence."""
        )
    
    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        task_handlers = {
            "revenue_prediction": self.predict_revenue,
            "churn_prediction": self.predict_churn,
            "demand_forecast": self.forecast_demand,
            "ai_ml_analysis": self.ai_ml_analysis
        }
        
        handler = task_handlers.get(task.task_type)
        if handler:
            return handler(db, task.params, task)
        return {"error": f"Unknown task type: {task.task_type}"}
    
    def predict_revenue(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered revenue prediction"""
        days = params.get("days", 30)
        
        historical = db.query(func.sum(Order.total_amount)).filter(
            Order.created_at >= datetime.utcnow() - timedelta(days=30),
            Order.status.in_(['Delivered', 'Shipped'])
        ).scalar() or 0
        
        avg_daily = historical / 30 if historical > 0 else 5000
        
        data = {
            "historical_30_day_revenue": float(historical),
            "avg_daily_revenue": round(avg_daily, 2),
            "prediction_days": days,
            "simple_prediction": round(avg_daily * days, 2)
        }
        
        # AI-enhanced prediction
        if self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(data, "Provide ML-based revenue prediction with confidence intervals")
            ai_prediction = ai_result.get("response", "AI prediction unavailable")
        else:
            ai_prediction = "AI prediction unavailable - using statistical baseline"
        
        data["ai_prediction"] = ai_prediction
        data["generated_at"] = datetime.utcnow().isoformat()
        
        return data
    
    def predict_churn(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered churn prediction"""
        sixty_days_ago = datetime.utcnow() - timedelta(days=60)
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        
        users = db.query(User).all()
        at_risk = []
        
        for user in users:
            last_order = db.query(Order).filter(Order.user_id == user.id).order_by(Order.created_at.desc()).first()
            
            if last_order:
                days_since_last_order = (datetime.utcnow() - last_order.created_at).days
                risk_score = 0
                
                if days_since_last_order > 60:
                    risk_score += 50
                if days_since_last_order > 30:
                    risk_score += 30
                
                total_orders = db.query(Order).filter(
                    Order.user_id == user.id,
                    Order.created_at >= sixty_days_ago
                ).count()
                
                if total_orders == 0 and days_since_last_order > 30:
                    risk_score += 20
                
                if risk_score > 50:
                    at_risk.append({
                        "user_id": user.id,
                        "email": user.email,
                        "risk_score": risk_score,
                        "days_since_last_order": days_since_last_order,
                        "last_order_date": last_order.created_at.isoformat()
                    })
        
        data = {
            "at_risk_customers": at_risk,
            "total_at_risk": len(at_risk),
            "total_customers": len(users)
        }
        
        # AI analysis
        if self.llm_service and self.llm_service.is_available():
            ai_result = self.analyze_with_llm(data, "Analyze churn risk and provide retention strategies")
            ai_strategy = ai_result.get("response", "AI analysis unavailable")
        else:
            ai_strategy = "AI insights unavailable"
        
        data["ai_retention_strategy"] = ai_strategy
        data["generated_at"] = datetime.utcnow().isoformat()
        
        return data
    
    def forecast_demand(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """ML-powered demand forecasting"""
        try:
            from app.services.demand_forecasting_service import demand_forecasting_service
            
            periods = params.get("days", 30)
            model_type = params.get("model_type", "all")
            
            # Get forecast from existing service
            forecast_result = demand_forecasting_service.train_and_forecast(
                db=db,
                model_type=model_type,
                periods=periods
            )
            
            # AI insights on forecast
            if self.llm_service and self.llm_service.is_available():
                ai_result = self.analyze_with_llm(
                    forecast_result,
                    "Analyze forecast results and provide business recommendations"
                )
                ai_insights = ai_result.get("response", "AI analysis unavailable")
            else:
                ai_insights = "AI insights unavailable"
            
            forecast_result["ai_insights"] = ai_insights
            return forecast_result
            
        except Exception as e:
            return {"error": str(e)}
    
    def ai_ml_analysis(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Pure AI-driven ML analysis"""
        # Enhance with RAG
        context = self.enhance_with_rag("machine learning business analytics", task)
        
        if self.llm_service and self.llm_service.is_available():
            query = params.get("query", "Analyze business performance and provide ML insights")
            
            result = self.llm_service.generate_with_rag(
                query=query,
                system_prompt=self.system_prompt,
                k=3
            )
            
            return {
                "analysis": result.get("response", "Analysis unavailable"),
                "rag_enhanced": result.get("rag_used", False),
                "model_used": result.get("model", "unknown")
            }
        
        return {"error": "LLM service not available"}


class AIDocumentIntelligenceAgent(BaseAIAgent):
    """Knowledge Concierge document intelligence agent"""
    
    def __init__(self):
        super().__init__(
            name="Knowledge Concierge Agent",
            description="RAG-enabled document guide for policies, manuals, uploaded files, summaries, and precise answers",
            system_prompt="""You are Knowledge Concierge, a document intelligence agent for retail operators.
Your job is to make uploaded knowledge easy to search, summarize, and use.

When processing documents:
1. Extract the policies, procedures, entities, and topics that matter operationally
2. Prefer grounded answers from retrieved context over broad assumptions
3. Summarize into decisions, exceptions, and next steps
4. Answer questions with traceable, document-based reasoning
5. Clearly say when the document set does not contain enough evidence

Use RAG context when available and keep responses precise, helpful, and audit-friendly."""
        )
    
    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        task_handlers = {
            "analyze_documents": self.analyze_documents,
            "extract_keywords": self.extract_keywords,
            "summarize_content": self.summarize_content,
            "semantic_search": self.semantic_search,
            "answer_question": self.answer_question
        }
        
        handler = task_handlers.get(task.task_type)
        if handler:
            return handler(db, task.params, task)
        return {"error": f"Unknown task type: {task.task_type}"}
    
    def analyze_documents(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered document analysis"""
        try:
            from app.services.document_search_service import user_document_search_service
            documents = user_document_search_service.list_documents()
            
            data = {
                "total_documents": len(documents),
                "documents": documents[:10]  # Limit for analysis
            }
            
            # AI analysis
            if self.llm_service and self.llm_service.is_available():
                ai_result = self.analyze_with_llm(data, "Analyze document collection and provide insights")
                ai_insights = ai_result.get("response", "AI analysis unavailable")
            else:
                ai_insights = "AI insights unavailable"
            
            data["ai_insights"] = ai_insights
            data["generated_at"] = datetime.utcnow().isoformat()
            
            return data
        except Exception as e:
            return {"error": str(e), "message": "Document search service not available"}
    
    def extract_keywords(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered keyword extraction"""
        text = params.get("text", "")
        
        if not text:
            return {"error": "No text provided"}
        
        if self.llm_service and self.llm_service.is_available():
            prompt = f"""Extract key topics, entities, and important keywords from the following text.
Return a JSON array of objects with 'keyword', 'category' (entity/topic/concept), and 'importance' (1-10).

Text: {text[:2000]}"""
            
            result = self.llm_service.create_structured_output(
                prompt=prompt,
                output_schema={
                    "keywords": [
                        {"keyword": "string", "category": "string", "importance": 1}
                    ]
                }
            )
            
            return {
                "keywords": result.get("structured_output", {}).get("keywords", []),
                "raw_response": result.get("response"),
                "success": result.get("success")
            }
        
        # Fallback to simple extraction
        import re
        words = re.findall(r'\b[A-Za-z]{4,}\b', text.lower())
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        top_keywords = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        
        return {
            "keywords": [{"keyword": word, "count": count} for word, count in top_keywords],
            "method": "simple_extraction",
            "ai_enhanced": False
        }
    
    def summarize_content(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """AI-powered content summarization"""
        text = params.get("text", "")
        max_length = params.get("max_length", 200)
        
        if not text:
            return {"error": "No text provided"}
        
        if self.llm_service and self.llm_service.is_available():
            # Enhance with RAG
            context = self.enhance_with_rag("document summarization best practices", task)
            
            prompt = f"""Summarize the following content in about {max_length} words.
Focus on key points, main arguments, and actionable insights.

Content: {text[:3000]}"""
            
            result = self.llm_service.generate_response(
                prompt=prompt,
                system_prompt=self.system_prompt,
                context=context
            )
            
            return {
                "summary": result.get("response", "Summary unavailable"),
                "original_length": len(text),
                "rag_enhanced": bool(context),
                "success": result.get("success")
            }
        
        return {"error": "LLM service not available for summarization"}
    
    def semantic_search(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Semantic search using vector store"""
        query = params.get("query", "")
        k = params.get("k", 5)
        
        if not query:
            return {"error": "No query provided"}
        
        if self.llm_service and self.llm_service.vectorstore:
            results = self.llm_service.vectorstore.similarity_search(query, k=k)
            
            return {
                "query": query,
                "results": results,
                "count": len(results)
            }
        
        return {"error": "Vector store not available for semantic search"}
    
    def answer_question(self, db: Session, params: Dict[str, Any], task: AgentTask) -> Dict[str, Any]:
        """Answer questions using RAG"""
        question = params.get("question", "")
        
        if not question:
            return {"error": "No question provided"}
        
        if self.llm_service and self.llm_service.is_available():
            result = self.llm_service.generate_with_rag(
                query=question,
                system_prompt=self.system_prompt,
                k=5
            )
            
            return {
                "question": question,
                "answer": result.get("response", "Unable to generate answer"),
                "rag_enhanced": result.get("rag_used", False),
                "context_preview": result.get("context_retrieved", "")[:200] + "..." if result.get("context_retrieved") else "",
                "success": result.get("success")
            }
        
        return {"error": "LLM service not available"}


class AIOperationsAgent(BaseAIAgent):
    """Lightweight operational agent for simulated retail workflows."""

    def __init__(self, name: str, description: str, focus: str):
        super().__init__(
            name=name,
            description=description,
            system_prompt=f"You are {name}. Simulate practical retail AI work for {focus}. Return concise operational recommendations."
        )
        self.focus = focus

    def execute_task(self, task: AgentTask, db: Session) -> Dict[str, Any]:
        products_count = db.query(Product).count()
        orders_count = db.query(Order).count()
        revenue = db.query(func.coalesce(func.sum(Order.total_amount), 0.0)).scalar() or 0.0
        return {
            "summary": f"{self.name} completed {task.task_type} for {self.focus}.",
            "state": "completed",
            "signals": {
                "products_scanned": products_count,
                "orders_reviewed": orders_count,
                "revenue_context": round(float(revenue), 2),
            },
            "recommendations": [
                f"Prioritize {self.focus} actions for high-stock and high-margin products.",
                "Review the execution timeline and retry failed tasks if any signal is stale.",
                "Escalate high-risk items to the admin dashboard for manual approval.",
            ],
            "timeline": [
                {"state": "queued", "label": "Task accepted", "at": datetime.utcnow().isoformat()},
                {"state": "processing", "label": "Retail signals analyzed", "at": datetime.utcnow().isoformat()},
                {"state": "completed", "label": "Action plan generated", "at": datetime.utcnow().isoformat()},
            ],
        }


class AIMultiAgentControlCenter:
    """AI-powered central orchestration hub with MCP-like protocol"""
    
    def __init__(self):
        self.agents: Dict[str, BaseAIAgent] = {
            "inventory": AIInventoryAgent(),
            "retail_analyst": AIRetailAnalystAgent(),
            "ml_insights": AIMLInsightsAgent(),
            "document_intelligence": AIDocumentIntelligenceAgent(),
            "pricing": AIOperationsAgent("Pricing Agent", "Optimizes price moves, markdown risk, and margin opportunities", "pricing"),
            "recommendation": AIOperationsAgent("Recommendation Agent", "Builds product suggestions and confidence-scored merchandising actions", "recommendations"),
            "customer_support": AIOperationsAgent("Customer Support Agent", "Simulates support triage, customer intent, and service recovery", "customer support"),
            "forecast": AIOperationsAgent("Forecast Agent", "Coordinates demand forecasts, revenue outlooks, and replenishment signals", "forecasting"),
        }
        self.task_queue: List[AgentTask] = []
        self.orchestration_logs: List[Dict[str, Any]] = []
        self.agent_communications: List[AgentMessage] = []
        self.llm_service = llm_service if AI_AVAILABLE else None
        
        logger.info(f"AI Multi-Agent Control Center initialized with {len(self.agents)} agents")
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents"""
        return {
            "agents": {name: agent.get_status() for name, agent in self.agents.items()},
            "total_agents": len(self.agents),
            "active_agents": sum(1 for a in self.agents.values() if a.status == AgentStatus.ACTIVE),
            "busy_agents": sum(1 for a in self.agents.values() if a.status == AgentStatus.BUSY),
            "queue_length": len(self.task_queue),
            "ai_available": self.llm_service is not None and self.llm_service.is_available(),
            "rag_available": self.llm_service is not None and self.llm_service.vectorstore is not None
        }
    
    def execute_task(self, agent_name: str, task_type: str, params: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """Execute a task through a specific agent with full tracking"""
        if agent_name not in self.agents:
            return {"error": f"Agent {agent_name} not found"}
        
        agent = self.agents[agent_name]
        task = AgentTask(agent_name=agent_name, task_type=task_type, params=params)
        task.timeline.append({"state": "queued", "label": "Task accepted by orchestrator", "at": task.created_at.isoformat()})
        self.orchestration_logs.append({
            "timestamp": task.created_at.isoformat(),
            "agent": agent_name,
            "task": task_type,
            "status": "queued",
            "task_id": task.id,
            "rag_enhanced": False
        })
        
        # Update agent status
        task.status = "processing"
        task.timeline.append({"state": "processing", "label": f"{agent.name} is processing retail signals", "at": datetime.utcnow().isoformat()})
        agent.status = AgentStatus.BUSY
        agent.last_activity = datetime.utcnow()
        
        logger.info(f"Executing task {task_type} on agent {agent_name}")
        
        try:
            # Execute task
            result = agent.execute_task(task, db)
            if isinstance(result, dict) and "timeline" not in result:
                result["timeline"] = task.timeline + [
                    {"state": "completed", "label": "Result generated and shared with control center", "at": datetime.utcnow().isoformat()}
                ]
            
            # Update task status
            task.result = result
            task.status = "completed"
            task.completed_at = datetime.utcnow()
            task.timeline.append({"state": "completed", "label": "Task completed", "at": task.completed_at.isoformat()})
            agent.tasks_completed += 1
            agent.status = AgentStatus.ACTIVE
            
            # Broadcast completion to other agents (MCP protocol)
            self._broadcast_task_completion(agent_name, task_type, result)
            
        except Exception as e:
            logger.error(f"Task execution failed: {e}")
            task.error = str(e)
            task.status = "failed"
            task.timeline.append({"state": "failed", "label": str(e), "at": datetime.utcnow().isoformat()})
            agent.tasks_failed += 1
            agent.status = AgentStatus.ERROR
            agent.health_score = max(0, agent.health_score - 10)
            result = {"error": str(e)}
        
        self.task_queue.append(task)
        
        # Log orchestration
        self.orchestration_logs.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": agent_name,
            "task": task_type,
            "status": task.status,
            "task_id": task.id,
            "rag_enhanced": task.rag_context is not None
        })
        
        return {
            "task_id": task.id,
            "status": task.status,
            "result": result,
            "error": task.error,
            "agent": agent_name,
            "task_type": task_type,
            "rag_enhanced": task.rag_context is not None,
            "execution_time": (task.completed_at - task.created_at).total_seconds() if task.completed_at else None,
            "timeline": task.timeline,
        }

    def retry_task(self, task_id: str, db: Session) -> Dict[str, Any]:
        """Retry a failed task by replaying its agent, task type, and params."""
        original = next((task for task in self.task_queue if task.id == task_id), None)
        if not original:
            return {"error": "Task not found"}
        if original.status != "failed":
            return {"error": "Only failed tasks can be retried"}
        return self.execute_task(original.agent_name, original.task_type, original.params, db)
    
    def _broadcast_task_completion(self, from_agent: str, task_type: str, result: Dict[str, Any]):
        """Broadcast task completion to other agents (MCP protocol)"""
        for agent_name, agent in self.agents.items():
            if agent_name != from_agent:
                message = AgentMessage(
                    from_agent=from_agent,
                    to_agent=agent_name,
                    message_type="task_complete",
                    content={"task_type": task_type, "summary": str(result)[:200]}
                )
                agent.receive_message(message)
                self.agent_communications.append(message)
    
    def orchestrate_multi_agent_task(self, task_plan: List[Dict[str, Any]], db: Session) -> Dict[str, Any]:
        """Orchestrate a complex task across multiple agents"""
        results = []
        
        for step in task_plan:
            agent_name = step.get("agent")
            task_type = step.get("task")
            params = step.get("params", {})
            
            # Execute task
            result = self.execute_task(agent_name, task_type, params, db)
            results.append(result)
            
            # If step failed, stop orchestration
            if result.get("status") == "failed":
                break
        
        return {
            "orchestration_id": str(uuid.uuid4()),
            "steps_executed": len(results),
            "results": results,
            "success": all(r.get("status") == "completed" for r in results)
        }
    
    def get_task_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent task execution history"""
        tasks = sorted(self.task_queue, key=lambda t: t.created_at, reverse=True)[:limit]
        return [task.to_dict() for task in tasks]
    
    def get_orchestration_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get orchestration logs"""
        return sorted(self.orchestration_logs, key=lambda x: x["timestamp"], reverse=True)[:limit]
    
    def get_agent_communications(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get inter-agent communications (MCP protocol logs)"""
        comms = sorted(self.agent_communications, key=lambda x: x.timestamp, reverse=True)[:limit]
        return [
            {
                "from": c.from_agent,
                "to": c.to_agent,
                "type": c.message_type,
                "content": c.content,
                "timestamp": c.timestamp.isoformat(),
                "message_id": c.message_id
            }
            for c in comms
        ]
    
    def reset_agent(self, agent_name: str) -> bool:
        """Reset an agent to idle state"""
        if agent_name in self.agents:
            self.agents[agent_name].status = AgentStatus.IDLE
            self.agents[agent_name].health_score = 100
            self.agents[agent_name].message_queue.clear()
            return True
        return False
    
    def add_to_knowledge_base(self, agent_name: str, content: str) -> bool:
        """Add content to an agent's knowledge base"""
        if agent_name in self.agents:
            self.agents[agent_name].knowledge_base.append(content)
            
            # Also add to vector store if available
            if self.llm_service and self.llm_service.vectorstore:
                return self.llm_service.vectorstore.add_documents(
                    documents=[content],
                    metadatas=[{"agent": agent_name, "timestamp": datetime.utcnow().isoformat()}]
                )
            return True
        return False


# Global AI control center instance
ai_multi_agent_center = AIMultiAgentControlCenter()
