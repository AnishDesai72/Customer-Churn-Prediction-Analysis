"""MySQL database integration for storing customers, churn predictions, and running analytical queries."""

from typing import Any, Dict, List, Optional
import mysql.connector
from mysql.connector import Error
import pandas as pd

from src.config import MYSQL_CONFIG, SQL_DIR


def get_connection(include_database: bool = True):
    """Create a MySQL connection using environment-configured credentials."""
    cfg = dict(MYSQL_CONFIG)
    if not include_database:
        cfg.pop("database", None)
    return mysql.connector.connect(**cfg)


def check_connection() -> Dict[str, Any]:
    """Test MySQL connectivity and return status metadata."""
    try:
        conn = get_connection(include_database=False)
        conn.close()
        return {"connected": True, "message": "MySQL connection successful."}
    except Error as exc:
        return {"connected": False, "message": f"MySQL connection failed: {exc}"}


def initialize_database() -> None:
    """Execute schema.sql to create the database, tables, and indexes."""
    schema_path = SQL_DIR / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")

    conn = get_connection(include_database=False)
    try:
        cursor = conn.cursor()
        for statement in schema_sql.split(";"):
            stmt = statement.strip()
            if stmt:
                try:
                    cursor.execute(stmt)
                except Error as exc:
                    # Ignore duplicate index error (1061) on repeated runs
                    if exc.errno != 1061:
                        raise
        conn.commit()
    finally:
        conn.close()


def upsert_customers_and_predictions(
    scored_df: pd.DataFrame,
    model_name: str,
) -> int:
    """Load cleaned customers and their churn predictions into MySQL."""
    conn = get_connection(include_database=True)
    try:
        cursor = conn.cursor()

        customer_sql = """
            INSERT INTO customers (
                customer_id, gender, senior_citizen, partner, dependents,
                tenure, tenure_group, phone_service, multiple_lines,
                internet_service, online_security, online_backup,
                device_protection, tech_support, streaming_tv, streaming_movies,
                contract_type, paperless_billing, payment_method,
                monthly_charges, total_charges, actual_churn, churn_flag
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            ON DUPLICATE KEY UPDATE
                tenure = VALUES(tenure),
                tenure_group = VALUES(tenure_group),
                contract_type = VALUES(contract_type),
                monthly_charges = VALUES(monthly_charges),
                total_charges = VALUES(total_charges),
                actual_churn = VALUES(actual_churn),
                churn_flag = VALUES(churn_flag)
        """

        customer_rows: List[tuple] = []
        for _, r in scored_df.iterrows():
            customer_rows.append(
                (
                    str(r["customerID"]),
                    str(r["gender"]),
                    str(r["SeniorCitizen"]),
                    str(r["Partner"]),
                    str(r["Dependents"]),
                    int(r["tenure"]),
                    str(r["tenure_group"]),
                    str(r["PhoneService"]),
                    str(r["MultipleLines"]),
                    str(r["InternetService"]),
                    str(r["OnlineSecurity"]),
                    str(r["OnlineBackup"]),
                    str(r["DeviceProtection"]),
                    str(r["TechSupport"]),
                    str(r["StreamingTV"]),
                    str(r["StreamingMovies"]),
                    str(r["Contract"]),
                    str(r["PaperlessBilling"]),
                    str(r["PaymentMethod"]),
                    float(r["MonthlyCharges"]),
                    float(r["TotalCharges"]),
                    str(r.get("Churn", "No")),
                    int(r.get("ChurnFlag", 0)),
                )
            )

        cursor.executemany(customer_sql, customer_rows)

        # Refresh predictions table for clean batch scoring
        cursor.execute("DELETE FROM churn_predictions")
        pred_sql = """
            INSERT INTO churn_predictions (
                customer_id, churn_probability, predicted_churn, risk_category, model_name
            ) VALUES (%s, %s, %s, %s, %s)
        """
        pred_rows = [
            (
                str(r["customerID"]),
                float(r["churn_probability"]),
                int(r["predicted_churn"]),
                str(r["risk_category"]),
                model_name,
            )
            for _, r in scored_df.iterrows()
        ]
        cursor.executemany(pred_sql, pred_rows)
        conn.commit()
        return len(pred_rows)
    finally:
        conn.close()


def run_query(sql: str, params: Optional[tuple] = None) -> pd.DataFrame:
    """Execute a SELECT query against MySQL and return results as a DataFrame."""
    conn = get_connection(include_database=True)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(sql, params or ())
        rows = cursor.fetchall()
        return pd.DataFrame(rows)
    finally:
        conn.close()


def get_analytical_summaries() -> Dict[str, pd.DataFrame]:
    """Run the core business intelligence SQL queries and return named DataFrames."""
    queries = {
        "risk_segmentation": """
            SELECT
                p.risk_category,
                c.tenure_group,
                COUNT(*) AS customer_count,
                ROUND(AVG(c.monthly_charges), 2) AS avg_monthly_charges
            FROM customers c
            JOIN churn_predictions p ON c.customer_id = p.customer_id
            GROUP BY p.risk_category, c.tenure_group
            ORDER BY FIELD(p.risk_category, 'High', 'Medium', 'Low'), c.tenure_group
        """,
        "overall_churn": """
            SELECT
                COUNT(*) AS total_customers,
                SUM(churn_flag) AS churned_customers,
                ROUND(AVG(churn_flag) * 100, 2) AS overall_churn_rate_pct,
                ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges
            FROM customers
        """,
        "high_risk_customers": """
            SELECT
                c.customer_id,
                c.contract_type,
                c.tenure,
                c.internet_service,
                c.payment_method,
                c.monthly_charges,
                p.churn_probability,
                p.risk_category
            FROM customers c
            JOIN churn_predictions p ON c.customer_id = p.customer_id
            WHERE p.risk_category = 'High'
            ORDER BY p.churn_probability DESC, c.monthly_charges DESC
            LIMIT 25
        """,
        "contract_churn": """
            SELECT
                c.contract_type,
                COUNT(*) AS total_customers,
                SUM(c.churn_flag) AS churned_customers,
                ROUND(AVG(c.churn_flag) * 100, 2) AS actual_churn_rate_pct,
                ROUND(AVG(p.churn_probability) * 100, 2) AS avg_predicted_prob_pct
            FROM customers c
            JOIN churn_predictions p ON c.customer_id = p.customer_id
            GROUP BY c.contract_type
            ORDER BY actual_churn_rate_pct DESC
        """,
        "revenue_at_risk": """
            SELECT
                p.risk_category,
                COUNT(*) AS customer_count,
                ROUND(SUM(c.monthly_charges), 2) AS total_monthly_revenue,
                ROUND(SUM(c.monthly_charges * p.churn_probability), 2) AS expected_monthly_revenue_at_risk
            FROM customers c
            JOIN churn_predictions p ON c.customer_id = p.customer_id
            GROUP BY p.risk_category
            ORDER BY FIELD(p.risk_category, 'High', 'Medium', 'Low')
        """,
    }
    return {name: run_query(sql) for name, sql in queries.items()}
