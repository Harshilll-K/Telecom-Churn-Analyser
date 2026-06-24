import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Telecom Churn Analytics", page_icon="📊", layout="wide")

st.title("📊 Telecom Churn Predictive Analytics Dashboard")
st.write("This dashboard showcases Exploratory Data Analysis (EDA) and trains Predictive ML Models to identify customer churn patterns.")
st.markdown("---")

# 1. Generate Synthetic Telecom Churn Dataset On the Fly
@st.cache_data
def load_telecom_data():
    # Simulating 1000 customers with 8 behavioral features
    X, y = make_classification(
        n_samples=1000, n_features=8, n_informative=6, 
        n_classes=2, weights=[0.75, 0.25], random_state=42
    )
    
    df = pd.DataFrame(X, columns=[
        'Tenure_Months', 'Monthly_Charges', 'Total_Charges', 
        'Data_Usage_GB', 'Customer_Service_Calls', 'Contract_Type', 
        'Tech_Support_Online', 'Paperless_Billing'
    ])
    
    # Scale variables to realistic telecom ranges
    df['Tenure_Months'] = np.abs((df['Tenure_Months'] * 12) + 24).astype(int)
    df['Monthly_Charges'] = np.abs((df['Monthly_Charges'] * 30) + 70).round(2)
    df['Total_Charges'] = (df['Tenure_Months'] * df['Monthly_Charges']).round(2)
    df['Data_Usage_GB'] = np.abs((df['Data_Usage_GB'] * 15) + 20).astype(int)
    df['Customer_Service_Calls'] = np.abs(df['Customer_Service_Calls'] * 2).astype(int)
    
    # Keep indicators close to 0 or 1
    df['Contract_Type'] = (df['Contract_Type'] > 0).astype(int)
    df['Tech_Support_Online'] = (df['Tech_Support_Online'] > 0).astype(int)
    df['Paperless_Billing'] = (df['Paperless_Billing'] > 0).astype(int)
    
    df['Churn'] = y
    return df

df = load_telecom_data()

# 2. Interactive Navigation Layout tabs
tab1, tab2, tab3 = st.tabs(["📋 View Dataset", "📈 Exploratory Data Analysis", "🤖 Model Training & Evaluation"])

with tab1:
    st.subheader("Raw Telecom Customer Registry")
    st.dataframe(df.head(10), use_container_width=True)
    st.metric(label="Total Customer Records Analyzed", value=len(df), delta="Churn Rate: ~25%")

with tab2:
    st.subheader("Exploratory Data Analysis (EDA)")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Customer Service Calls vs Churn Distribution**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x='Churn', y='Customer_Service_Calls', data=df, ax=ax, palette="Set2")
        ax.set_xticklabels(['Retained', 'Churned'])
        st.pyplot(fig)
        st.caption("Insight: Customers who eventually churn show a noticeable spike in customer support calls.")

    with col2:
        st.write("**Monthly Charges vs Tenure Timeline Correlation**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(x='Tenure_Months', y='Monthly_Charges', hue='Churn', data=df, ax=ax, alpha=0.7)
        st.pyplot(fig)
        st.caption("Insight: High monthly charges matched with brief tenure display high classification density for churn.")

with tab3:
    st.subheader("Predictive Machine Learning Modeling")
    
    # Train-Test Splitting Pipeline
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Sidebar Model Parameter Controls
    st.sidebar.header("Hyperparameter Tuning")
    max_depth = st.sidebar.slider("Decision Tree Max Depth", min_value=2, max_value=15, value=5)
    c_value = st.sidebar.slider("Logistic Regression Regularization (C)", min_value=0.01, max_value=10.0, value=1.0)
    
    # Model selections
    model_choice = st.selectbox("Select Model Architecture to Train:", ["Logistic Regression", "Decision Tree Classifier"])
    
    if st.button("Execute Algorithm Training"):
        if model_choice == "Logistic Regression":
            model = LogisticRegression(C=c_value, max_iter=1000)
        else:
            model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            
        # Fitting and Training
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        # Performance Evaluation Metrics calculations
        acc = accuracy_score(y_test, predictions)
        
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.success(f"### Trained Model Accuracy: **{acc*100:.2f}%**")
            st.write("**Classification Matrix Metrics Report:**")
            report_dict = classification_report(y_test, predictions, output_dict=True)
            st.json(report_dict)
            
        with m_col2:
            st.write("**Confusion Matrix Heatmap Visualization**")
            cm = confusion_matrix(y_test, predictions)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                        xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])
            plt.ylabel('Actual Label')
            plt.xlabel('Predicted Label')
            st.pyplot(fig)