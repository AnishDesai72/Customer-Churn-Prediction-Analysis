-- MySQL Schema for Customer Churn Prediction & Analysis

CREATE DATABASE IF NOT EXISTS customer_churn_db;
USE customer_churn_db;

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(32) PRIMARY KEY,
    gender VARCHAR(16) NOT NULL,
    senior_citizen VARCHAR(8) NOT NULL,
    partner VARCHAR(8) NOT NULL,
    dependents VARCHAR(8) NOT NULL,
    tenure INT NOT NULL,
    tenure_group VARCHAR(16) NOT NULL,
    phone_service VARCHAR(32) NOT NULL,
    multiple_lines VARCHAR(32) NOT NULL,
    internet_service VARCHAR(32) NOT NULL,
    online_security VARCHAR(32) NOT NULL,
    online_backup VARCHAR(32) NOT NULL,
    device_protection VARCHAR(32) NOT NULL,
    tech_support VARCHAR(32) NOT NULL,
    streaming_tv VARCHAR(32) NOT NULL,
    streaming_movies VARCHAR(32) NOT NULL,
    contract_type VARCHAR(32) NOT NULL,
    paperless_billing VARCHAR(8) NOT NULL,
    payment_method VARCHAR(64) NOT NULL,
    monthly_charges DECIMAL(10, 2) NOT NULL,
    total_charges DECIMAL(12, 2) NOT NULL,
    actual_churn VARCHAR(8) NOT NULL,
    churn_flag TINYINT(1) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(32) NOT NULL,
    churn_probability DECIMAL(6, 4) NOT NULL,
    predicted_churn TINYINT(1) NOT NULL,
    risk_category ENUM('Low', 'Medium', 'High') NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_customer_prediction
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        ON DELETE CASCADE
);

CREATE INDEX idx_customers_contract ON customers(contract_type);
CREATE INDEX idx_customers_churn ON customers(churn_flag);
CREATE INDEX idx_predictions_risk ON churn_predictions(risk_category);
CREATE INDEX idx_predictions_prob ON churn_predictions(churn_probability);
