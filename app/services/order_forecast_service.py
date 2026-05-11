from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models import Order


class OrderForecastService:
    """Dependency-light forecasting from real order history or uploaded CSV data."""

    def get_order_forecast_data(self, db: Session) -> List[Dict[str, Any]]:
        rows = (
            db.query(
                func.date(Order.created_at).label("date"),
                func.count(Order.id).label("total_orders"),
                func.coalesce(func.sum(Order.total_amount), 0).label("revenue"),
            )
            .group_by(func.date(Order.created_at))
            .order_by(func.date(Order.created_at).asc())
            .all()
        )

        return [
            {
                "date": str(row.date),
                "totalOrders": int(row.total_orders or 0),
                "revenue": round(float(row.revenue or 0), 2),
            }
            for row in rows
        ]

    def normalize_history(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        daily: Dict[str, Dict[str, Any]] = {}
        for row in rows or []:
            try:
                date_value = row.get("date")
                if hasattr(date_value, "strftime"):
                    date_key = date_value.strftime("%Y-%m-%d")
                else:
                    date_key = datetime.strptime(str(date_value), "%Y-%m-%d").strftime("%Y-%m-%d")

                orders = float(row.get("totalOrders", row.get("orders", 0)) or 0)
                revenue = float(row.get("revenue", 0) or 0)
            except (TypeError, ValueError):
                continue

            if orders < 0 or revenue < 0:
                continue

            if date_key not in daily:
                daily[date_key] = {"date": date_key, "totalOrders": 0.0, "revenue": 0.0}
            daily[date_key]["totalOrders"] += orders
            daily[date_key]["revenue"] += revenue

        return [
            {
                "date": item["date"],
                "totalOrders": round(item["totalOrders"], 2),
                "revenue": round(item["revenue"], 2),
            }
            for item in sorted(daily.values(), key=lambda value: value["date"])
        ]

    def build_forecast(self, history: List[Dict[str, Any]], days: int = 7) -> Dict[str, Any]:
        history = self.normalize_history(history)
        if not history:
            return {
                "history": [],
                "forecast": [],
                "summary": {
                    "totalOrders": 0,
                    "totalRevenue": 0,
                    "averageDailySales": 0,
                    "forecastedNext7Days": 0,
                    "growthRate": 0,
                },
                "warning": "No order history is available yet.",
            }

        order_values = [float(item["totalOrders"]) for item in history]
        revenue_values = [float(item["revenue"]) for item in history]
        window = min(7, len(history))
        avg_orders = sum(order_values[-window:]) / window
        avg_revenue = sum(revenue_values[-window:]) / window

        order_slope = 0.0
        revenue_slope = 0.0
        if len(history) >= 2:
            order_slope = (order_values[-1] - order_values[0]) / max(1, len(history) - 1)
            revenue_slope = (revenue_values[-1] - revenue_values[0]) / max(1, len(history) - 1)

        last_date = datetime.strptime(history[-1]["date"], "%Y-%m-%d").date()
        forecast = []
        for offset in range(1, days + 1):
            forecast.append(
                {
                    "date": (last_date + timedelta(days=offset)).isoformat(),
                    "forecastOrders": round(max(0, avg_orders + order_slope * offset), 2),
                    "forecastRevenue": round(max(0, avg_revenue + revenue_slope * offset), 2),
                }
            )

        previous = sum(revenue_values[-14:-7]) if len(revenue_values) >= 14 else sum(revenue_values[:window])
        current = sum(revenue_values[-7:])
        growth = ((current - previous) / previous * 100) if previous else 0

        return {
            "history": history,
            "forecast": forecast,
            "summary": {
                "totalOrders": int(sum(order_values)),
                "totalRevenue": round(sum(revenue_values), 2),
                "averageDailySales": round(sum(revenue_values) / len(revenue_values), 2),
                "forecastedNext7Days": round(sum(item["forecastRevenue"] for item in forecast[:7]), 2),
                "growthRate": round(growth, 2),
            },
            "warning": "Not enough order history for accurate forecasting." if len(history) < 30 else None,
        }


order_forecast_service = OrderForecastService()
