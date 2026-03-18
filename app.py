import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from fpdf import FPDF
import os

# --- CONFIGURATION ---
st.set_page_config(page_title="Ultimate Diabetes AI", layout="wide", initial_sidebar_state="expanded")

# --- DATA LOADING ---
@st.cache_data
def load_data():
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    if not csv_files:
        st.error("❌ No CSV found!")
        return None, None, None
    filename = csv_files[0]
    try:
        df = pd.read_csv(filename)
        if df.columns[0] != 'Pregnancies': df.columns = columns
        df = df.apply(pd.to_numeric, errors='coerce')
        # Cleaning
        cols = ['Glucose', 'BloodPressure', 'BMI', 'Insulin']
        df[cols] = df[cols].replace(0, np.nan)
        df.fillna(df.mean(), inplace=True)
        return df, filename, columns
    except Exception as e:
        st.error(f"Error: {e}")
        return None, None, None

df, csv_name, cols = load_data()

if df is None:
    st.stop()

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled = scaler.transform(X)

# --- MODEL TRAINING & SELECTION ---
def train_models():
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier()
    }
    
    results = {}
    trained_models = {}
    
    with st.spinner("Training AI Models..."):
        for name, model in models.items():
            if name in ["Logistic Regression", "KNN"]:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
                acc = accuracy_score(y_test, preds)
                results[name] = acc
                trained_models[name] = model
            else:
                model.fit(X_train, y_train) 
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                results[name] = acc
                trained_models[name] = model
                
    best_model_name = max(results, key=results.get)
    return results, trained_models, best_model_name

model_results, trained_models, best_model_name = train_models()

# --- SIDEBAR & NAVIGATION ---
st.sidebar.title("🏥 Navigation")
page = st.sidebar.radio("Select Page", ["🔮 Prediction", "📊 Analytics", "🏆 Model Performance", "⚙️ Settings"])

# Dark Mode Toggle
dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=False)

if dark_mode:
    st.markdown("""
    <style>
    .stApp { background-color: #1e1e1e; color: white; }
    .css-1d391kg { color: white; }
    </style>
    """, unsafe_allow_html=True)

# =============================================================================
# PAGE 1: PREDICTION
# =============================================================================
if page == "🔮 Prediction":
    st.title(f"🔮 AI Diabetes Prediction (Using {best_model_name})")
    st.info(f"🤖 **Best Model Automatically Selected:** {best_model_name} (Accuracy: {model_results[best_model_name]*100:.2f}%)")

    # Inputs
    with st.sidebar:
        st.header("Patient Details")
        p_reg = st.slider("Pregnancies", 0, 17, 3)
        p_glu = st.slider("Glucose", 0, 200, 120)
        p_bp = st.slider("Blood Pressure", 0, 140, 70)
        p_skin = st.slider("Skin Thickness", 0, 100, 20)
        p_ins = st.slider("Insulin", 0, 900, 80)
        p_bmi = st.slider("BMI", 0.0, 70.0, 32.0)
        p_dpf = st.slider("Diabetes Pedigree", 0.0, 3.0, 0.5)
        p_age = st.slider("Age", 10, 100, 30)

    input_data = np.array([[p_reg, p_glu, p_bp, p_skin, p_ins, p_bmi, p_dpf, p_age]])
    input_df = pd.DataFrame(input_data, columns=X.columns)
    
    # Scaling for models that need it
    input_scaled = scaler.transform(input_data)

    # Prediction Logic
    if st.button("🔍 Analyze Now", type="primary"):
        model = trained_models[best_model_name]
        
        # Choose correct input type
        if best_model_name in ["Logistic Regression", "KNN"]:
            prediction = model.predict(input_scaled)[0]
            proba = model.predict_proba(input_scaled)[0][1]
        else:
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0][1]

        risk_percent = proba * 100
        
        # 1. Risk Level Logic
        if risk_percent < 40:
            risk_lvl = "Low Risk"
            color = "green"
        elif risk_percent < 70:
            risk_lvl = "Medium Risk"
            color = "orange"
        else:
            risk_lvl = "High Risk"
            color = "red"

        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            st.subheader("Risk Assessment")
            st.metric("Risk Level", risk_lvl)
            # Gauge Chart (FIXED COLORS)
            fig = go.Figure(go.Indicator(
                mode = "gauge+number", value = risk_percent,
                title = {'text': "Probability %"},
                gauge = {'axis': {'range': [0, 100]},
                         'bar': {'color': color},
                         'steps': [
                             {'range': [0, 40], 'color': "#90EE90"}, # Light Green
                             {'range': [40, 70], 'color': "#FFD700"}, # Gold/Yellow
                             {'range': [70, 100], 'color': "#ffcccc"} # Light Red Hex
                         ]}
            ))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Diagnosis")
            if prediction == 1:
                st.error("### Diabetic")
            else:
                st.success("### Non-Diabetic")
            
            st.write(f"**Confidence:** {risk_percent:.2f}%")

        with col3:
            st.subheader("Health Tips")
            if prediction == 1:
                st.warning("🥗 **Diet:** Low carbs, high fiber.")
                st.write("🏃 **Exercise:** 30 mins walking daily.")
                st.write("💊 **Action:** Consult a doctor.")
            else:
                st.info("🥗 **Diet:** Maintain balanced diet.")
                st.write("🏃 **Exercise:** Stay active.")
                st.write("✅ **Action:** Regular checkups.")

        # 2. AI Explanation (SHAP)
        if best_model_name in ["Random Forest", "Decision Tree"]:
            st.subheader("🧠 AI Explanation (Why?)")
            st.write("Blue bars push risk down, Red bars push risk up.")
            try:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(input_data)
                vals = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
                plt.figure()
                shap.force_plot(explainer.expected_value[1], vals[0], input_df.iloc[0], matplotlib=True)
                st.pyplot(plt)
                plt.clf()
            except:
                st.write("SHAP visualization unavailable for this configuration.")

        # 3. PDF Report
        st.subheader("📄 Download Report")
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(200, 10, txt="Diabetes Prediction Report", ln=1, align='C')
        pdf.set_font("Arial", '', 12)
        pdf.cell(200, 10, txt=f"Model Used: {best_model_name}", ln=1)
        pdf.cell(200, 10, txt=f"Result: {risk_lvl}", ln=1)
        pdf.cell(200, 10, txt=f"Probability: {risk_percent:.2f}%", ln=1)
        pdf.ln(10)
        pdf.cell(200, 10, txt="Patient Data:", ln=1)
        for idx, col in enumerate(input_df.columns):
            val = input_df.iloc[0][idx]
            # Convert to string to prevent FPDF errors
            pdf.cell(200, 10, txt=f"{col}: {str(val)}", ln=1)
        
        pdf_output = "report.pdf"
        pdf.output(pdf_output)
        
        with open(pdf_output, "rb") as f:
            st.download_button("Download PDF Report", f, file_name="diabetes_report.pdf")

# =============================================================================
# PAGE 2: ANALYTICS
# =============================================================================
elif page == "📊 Analytics":
    st.title("📊 Data Analytics Dashboard")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", len(df))
    c2.metric("Diabetic", df['Outcome'].sum())
    c3.metric("Avg Glucose", f"{df['Glucose'].mean():.1f}")
    c4.metric("Avg BMI", f"{df['BMI'].mean():.1f}")

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Age Distribution")
        fig = px.histogram(df, x="Age", color="Outcome", nbins=20, title="Age vs Diabetes")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("BMI Distribution")
        fig = px.box(df, x="Outcome", y="BMI", color="Outcome", title="BMI by Outcome")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Matrix")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# =============================================================================
# PAGE 3: MODEL PERFORMANCE
# =============================================================================
elif page == "🏆 Model Performance":
    st.title("🏆 Model Comparison & Metrics")
    
    # Accuracy Bar Chart
    st.subheader("Accuracy Comparison")
    df_acc = pd.DataFrame(list(model_results.items()), columns=['Model', 'Accuracy'])
    fig = px.bar(df_acc, x='Model', y='Accuracy', color='Accuracy', text='Accuracy')
    st.plotly_chart(fig, use_container_width=True)
    
    # ROC Curve for Best Model
    st.subheader(f"ROC Curve - {best_model_name}")
    model = trained_models[best_model_name]
    
    if best_model_name in ["Logistic Regression", "KNN"]:
        y_score = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_score = model.predict_proba(X_test)[:, 1]
        
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    
    fig_go = go.Figure()
    fig_go.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC curve (area = {roc_auc:.2f})'))
    fig_go.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')))
    fig_go.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate')
    st.plotly_chart(fig_go, use_container_width=True)

    # Confusion Matrix
    st.subheader(f"Confusion Matrix - {best_model_name}")
    if best_model_name in ["Logistic Regression", "KNN"]:
        preds = model.predict(X_test_scaled)
    else:
        preds = model.predict(X_test)
        
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)

elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    st.write("Application Settings")
    st.write(f"Dataset loaded: {csv_name}")
    st.write("Total Records:", len(df))