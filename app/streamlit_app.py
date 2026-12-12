"""Interactive Streamlit Dashboard for Customer Churn Prediction & Analysis."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    FEATURE_ENGINEERED_DATA_PATH,
    MODEL_COMPARISON_CSV,
    MODEL_METADATA_PATH,
)
from src.data_loader import load_raw_data
from src.database import (
    check_connection,
    get_analytical_summaries,
    initialize_database,
    upsert_customers_and_predictions,
)
from src.predict import predict_batch, predict_single_customer
from src.preprocessing import run_preprocessing_pipeline

st.set_page_config(
    page_title="Customer Churn Prediction & Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading and scoring customer dataset...")
def load_scored_dataset() -> pd.DataFrame:
    if FEATURE_ENGINEERED_DATA_PATH.exists():
        df = pd.read_csv(FEATURE_ENGINEERED_DATA_PATH)
    else:
        _, df = run_preprocessing_pipeline(load_raw_data(), save=True)
    return predict_batch(df)


@st.cache_data
def load_model_metadata() -> dict:
    if MODEL_METADATA_PATH.exists():
        return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    if MODEL_COMPARISON_CSV.exists():
        return pd.read_csv(MODEL_COMPARISON_CSV)
    return pd.DataFrame()


def render_overview_tab(df: pd.DataFrame) -> None:
    st.subheader("Executive Overview")

    total_customers = len(df)
    churned_customers = int(df["ChurnFlag"].sum())
    churn_rate = df["ChurnFlag"].mean() * 100
    avg_monthly = df["MonthlyCharges"].mean()
    monthly_rev_at_risk = (df["MonthlyCharges"] * df["churn_probability"]).sum()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    col4.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")
    col5.metric("Expected Monthly Rev at Risk", f"${monthly_rev_at_risk:,.0f}")

    st.divider()
    left, right = st.columns(2)

    with left:
        risk_counts = (
            df["risk_category"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
            .reset_index()
        )
        risk_counts.columns = ["Risk Category", "Customers"]
        fig_risk = px.pie(
            risk_counts,
            names="Risk Category",
            values="Customers",
            color="Risk Category",
            color_discrete_map={"High": "#e76f51", "Medium": "#f4a261", "Low": "#2a9d8f"},
            title="Customer Segmentation by Predicted Churn Risk",
            hole=0.45,
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with right:
        comp_df = load_model_comparison()
        if not comp_df.empty:
            st.markdown("#### Model Performance Comparison")
            st.dataframe(
                comp_df.style.format(
                    {
                        "CV_ROC_AUC": "{:.4f}",
                        "CV_Recall": "{:.4f}",
                        "Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1-Score": "{:.4f}",
                        "ROC-AUC": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            meta = load_model_metadata()
            if meta:
                st.info(
                    f"Active Production Model: **{meta.get('best_model_name')}** "
                    f"(ROC-AUC: `{meta['test_metrics']['ROC-AUC']:.4f}`, "
                    f"Recall: `{meta['test_metrics']['Recall']:.4f}`)"
                )


def render_analytics_tab(df: pd.DataFrame) -> None:
    st.subheader("Customer Churn Analytics")

    c1, c2 = st.columns(2)
    with c1:
        churn_dist = df["Churn"].value_counts().reset_index()
        churn_dist.columns = ["Churn", "Count"]
        fig_dist = px.bar(
            churn_dist,
            x="Churn",
            y="Count",
            color="Churn",
            color_discrete_map={"No": "#2a9d8f", "Yes": "#e76f51"},
            title="Historical Churn Distribution",
            text_auto=True,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:
        contract_df = (
            df.groupby("Contract", as_index=False)
            .agg(ChurnRate=("ChurnFlag", lambda s: s.mean() * 100), Customers=("customerID", "count"))
            .sort_values("ChurnRate", ascending=False)
        )
        fig_contract = px.bar(
            contract_df,
            x="Contract",
            y="ChurnRate",
            color="ChurnRate",
            color_continuous_scale="Reds",
            title="Churn Rate (%) by Contract Type",
            text=contract_df["ChurnRate"].map(lambda v: f"{v:.1f}%"),
        )
        fig_contract.update_layout(yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_contract, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_tenure = px.histogram(
            df,
            x="tenure",
            color="Churn",
            barmode="overlay",
            nbins=30,
            color_discrete_map={"No": "#2a9d8f", "Yes": "#e76f51"},
            title="Churn Distribution by Tenure (Months)",
        )
        st.plotly_chart(fig_tenure, use_container_width=True)

    with c4:
        pay_df = (
            df.groupby("PaymentMethod", as_index=False)
            .agg(ChurnRate=("ChurnFlag", lambda s: s.mean() * 100))
            .sort_values("ChurnRate", ascending=True)
        )
        fig_pay = px.bar(
            pay_df,
            x="ChurnRate",
            y="PaymentMethod",
            orientation="h",
            color="ChurnRate",
            color_continuous_scale="Sunsetdark",
            title="Churn Rate (%) by Payment Method",
            text=pay_df["ChurnRate"].map(lambda v: f"{v:.1f}%"),
        )
        fig_pay.update_layout(xaxis_title="Churn Rate (%)")
        st.plotly_chart(fig_pay, use_container_width=True)

    st.divider()
    rev_df = (
        df.groupby("risk_category", as_index=False)
        .agg(
            Customers=("customerID", "count"),
            TotalMonthlyRevenue=("MonthlyCharges", "sum"),
            ExpectedRevenueAtRisk=("MonthlyCharges", lambda s: (s * df.loc[s.index, "churn_probability"]).sum()),
        )
    )
    rev_df["risk_category"] = pd.Categorical(rev_df["risk_category"], categories=["High", "Medium", "Low"], ordered=True)
    rev_df = rev_df.sort_values("risk_category")

    fig_rev = px.bar(
        rev_df,
        x="risk_category",
        y=["TotalMonthlyRevenue", "ExpectedRevenueAtRisk"],
        barmode="group",
        title="Monthly Revenue vs. Expected Revenue at Risk by Risk Segment",
        labels={"value": "Monthly Revenue ($)", "risk_category": "Risk Category", "variable": "Metric"},
    )
    st.plotly_chart(fig_rev, use_container_width=True)


def render_prediction_tab() -> None:
    st.subheader("Individual Customer Churn Risk Predictor")
    st.write("Enter customer profile and subscription details to predict churn probability and receive retention recommendations.")

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=6)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=85.0, step=1.0)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=12000.0,
                value=float(tenure * monthly_charges),
                step=10.0,
            )

        with col2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with col3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", use_container_width=True)

    if submitted:
        customer_payload = {
            "customerID": "NEW-CUSTOMER",
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        result = predict_single_customer(customer_payload)
        prob = result["churn_probability"]
        risk = result["risk_category"]

        st.divider()
        res_left, res_right = st.columns([1, 1.5])

        with res_left:
            gauge_color = "#e76f51" if risk == "High" else ("#f4a261" if risk == "Medium" else "#2a9d8f")
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": f"Churn Probability ({risk} Risk)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {"range": [0, 35], "color": "#d8f3dc"},
                            {"range": [35, 65], "color": "#ffe8cc"},
                            {"range": [65, 100], "color": "#ffd6cc"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(t=50, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_right:
            st.markdown(f"### Risk Classification: **{risk} Risk**")
            st.markdown(f"**Predicted Churn:** `{result['churn_prediction']}` (`{prob:.2%}`)")
            st.markdown("#### Actionable Retention Recommendations")
            for rec in result["recommendations"]:
                st.markdown(f"- {rec}")


def render_sql_tab(df: pd.DataFrame) -> None:
    st.subheader("MySQL Database Integration & Analytical Queries")
    status = check_connection()

    if not status["connected"]:
        st.warning(
            f"MySQL is not currently connected ({status['message']}). "
            "Configure your `.env` credentials (`MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`) "
            "to enable live MySQL syncing and querying."
        )
        return

    st.success("Connected to MySQL Server.")
    if st.button("Initialize Schema & Sync Predictions to MySQL", type="primary"):
        meta = load_model_metadata()
        model_name = meta.get("best_model_name", "Best Churn Model")
        initialize_database()
        inserted = upsert_customers_and_predictions(df, model_name=model_name)
        st.success(f"Synced {inserted:,} customer records and predictions to MySQL.")

    try:
        summaries = get_analytical_summaries()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Contract-Wise Churn Analysis (SQL)")
            st.dataframe(summaries["contract_churn"], use_container_width=True, hide_index=True)
        with col2:
            st.markdown("#### Monthly Revenue at Risk (SQL)")
            st.dataframe(summaries["revenue_at_risk"], use_container_width=True, hide_index=True)

        st.markdown("#### Top High-Risk Customers (SQL)")
        st.dataframe(summaries["high_risk_customers"], use_container_width=True, hide_index=True)
    except Exception as exc:
        st.info(f"Click **Initialize Schema & Sync Predictions to MySQL** above to populate tables. Details: {exc}")


def main() -> None:
    st.title("📊 Customer Churn Prediction & Retention Analytics")
    st.caption("End-to-end Machine Learning, SQL, and Business Intelligence system for telecom customer retention.")

    df = load_scored_dataset()

    with st.sidebar:
        st.header("Filters")
        contracts = st.multiselect(
            "Contract Type",
            options=sorted(df["Contract"].unique()),
            default=sorted(df["Contract"].unique()),
        )
        risk_levels = st.multiselect(
            "Predicted Risk Category",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
        filtered_df = df[df["Contract"].isin(contracts) & df["risk_category"].isin(risk_levels)]
        st.metric("Filtered Customers", f"{len(filtered_df):,}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Overview", "🔍 Customer Analytics", "🎯 Churn Predictor", "🗄️ MySQL Analytics"]
    )

    with tab1:
        render_overview_tab(filtered_df)
    with tab2:
        render_analytics_tab(filtered_df)
    with tab3:
        render_prediction_tab()
    with tab4:
        render_sql_tab(df)


if __name__ == "__main__":
    main()
