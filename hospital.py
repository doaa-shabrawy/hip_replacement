import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score


# ================================
# Load Dataset
# ================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("hospital_inpatient_discharges_totalhipreplacement.csv")
    except FileNotFoundError:
        st.error("CSV file not found. Please ensure it's in the same directory.")
        df = pd.DataFrame()
    return df

df = load_data()


# ================================
# Page Setup with Landing Image
# ================================
import base64

st.set_page_config(page_title="Healthcare Analytics App", layout="wide")
#st.title("Healthcare Analytics – Hip Replacement Care")

# Load and encode image
with open("2215-removebg-preview.png", "rb") as f:
    img_data = base64.b64encode(f.read()).decode()

# Display styled image
st.markdown(f"""
    <style>
        .styled-image {{
            display: flex;
            justify-content: right;
            align-items: right;
            margin-top: -50px;
            margin-bottom: -200px;
            margin-right: -50px;
        }}
        .styled-image img {{
            margin-top: -5px;
            margin-bottom: 50px;
            margin-right: -20px;
            width: 300px; /* adjust width as needed */
        }}
    </style>

    <div class="styled-image">
        <img src="data:image/png;base64,{img_data}">
    </div>
""", unsafe_allow_html=True)

# ================================
# Feature Engineering Function
# ================================
def apply_feature_engineering(df):
    if 'apr_severity_of_illness_code' in df.columns:
        df['high_risk_readmission'] = (df['apr_severity_of_illness_code'] >= 3).astype(int)
    if 'total_charges' in df.columns and 'total_costs' in df.columns:
        df["Charge_to_Cost_Ratio"] = df["total_charges"] / df["total_costs"]
    if 'total_costs' in df.columns and 'length_of_stay' in df.columns:
        df["Efficiency_Index"] = df["total_costs"] / df["length_of_stay"]

    def cap_outliers(series):
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        return series.clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)
    for col in ["total_charges", "total_costs", "length_of_stay"]:
        if col in df.columns:
            df[col] = cap_outliers(df[col])
    return df

df = apply_feature_engineering(df)

# ================================
# Page Setup
# ================================
st.set_page_config(page_title="Healthcare Analytics App", layout="wide")
st.title("Healthcare Analytics – Hip Replacement Care")

# Sidebar Navigation
section = st.sidebar.radio("Navigate to:", [
    "1. Data Overview",
    "2. Cleaning & Feature Engineering",
    "3. EDA",
    "4. Prediction",
    "5. Model Comparison Dashboard",
    "6. User Input Prediction"
])

# ================================
# Section 1: Data Overview
# ================================
if section == "1. Data Overview":
    st.header("1. Data Overview")
    if not df.empty:
        st.dataframe(df.head())
        st.write("Shape:", df.shape)
        st.write("Data Types:", df.dtypes)
        st.subheader("Missing Values")
        st.dataframe(df.isna().sum())
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().T)

# ================================
# Section 2: Cleaning & Feature Engineering
# ================================
elif section == "2. Cleaning & Feature Engineering":
    st.header("2. Cleaning & Feature Engineering")
    df = apply_feature_engineering(df)
    st.success("Feature engineering applied successfully.")
    st.dataframe(df.head())

# ================================
# Section 3: EDA
# ================================
elif section == "3. EDA":
    st.header("3. Exploratory Data Analysis")
    if not df.empty:
        # Histograms, pies, scatter matrix, correlation heatmap
        st.subheader("Univariate Analysis – Numerical Columns")
        st.plotly_chart(px.histogram(df, x='operating_certificate_number', title='Operating Certificate Number Distribution', width=700, color_discrete_sequence=["lightcoral"]))
        st.plotly_chart(px.histogram(df, x='length_of_stay', title='Length Of Stay Distribution', width=700, color_discrete_sequence=["lightblue"]))
        st.plotly_chart(px.histogram(df, x='apr_severity_of_illness_code', title='Severity Of Illness Code Distribution', width=700, color_discrete_sequence=["lightgreen"]))
        st.plotly_chart(px.histogram(df, x='total_charges', title='Total Charges Distribution', width=700, color_discrete_sequence=["lightcoral"]))
        st.plotly_chart(px.histogram(df, x='total_costs', title='Total Costs Distribution', width=700, color_discrete_sequence=["#E48F72"]))

        st.subheader("Univariate Analysis – Categorical Columns")
        st.plotly_chart(px.pie(df, names="health_service_area", title="Health Service Area"))
        st.plotly_chart(px.pie(df, names="apr_severity_of_illness_description", title="Severity of Illness Description"))
        st.plotly_chart(px.pie(df, names="age_group", title="Age Group"))
        st.plotly_chart(px.pie(df, names="race", title="Race"))

        st.subheader("Bivariate Analysis")
        num_cols = df.select_dtypes(include='number').columns.tolist()
        st.plotly_chart(px.scatter_matrix(df, dimensions=num_cols, width=1200, height=1200))

        st.subheader("Multivariate Analysis")
        corr = df.select_dtypes(include='number').corr()
        st.plotly_chart(px.imshow(corr, height=700, width=700, text_auto=True))

# ================================
# ================================
# Section 4: Prediction
# ================================
elif section == "4. Prediction":
    st.header("4. Predict Outcomes Using Saved Models")
    model_choice = st.selectbox("Choose a target to predict:", ["Length of Stay", "Total Costs", "High Risk Readmission"])
    model_files = {
        "Length of Stay": "LOS_v1.pkl",
        "Total Costs": "Costs_v1.pkl",
        "High Risk Readmission": "Readmission_v1.pkl"
    }
    filename = model_files[model_choice]

    try:
        pipeline = joblib.load(filename)
        target_col = {
            "Length of Stay": "length_of_stay",
            "Total Costs": "total_costs",
            "High Risk Readmission": "high_risk_readmission"
        }[model_choice]

        # Apply feature engineering and drop target column
        X = apply_feature_engineering(df.copy())
        X = X.drop(columns=[target_col], errors="ignore")

        predictions = pipeline.predict(X)
        if model_choice == "Length of Stay":
            predictions = np.exp(predictions)

        st.subheader("Prediction Results")
        st.dataframe(pd.DataFrame({f"Predicted {model_choice}": predictions}))

        st.subheader("Model Explainability")
        viz_choice = st.radio("Choose visualization type:", ["Feature Importance", "SHAP Summary Plot"])
        if viz_choice == "Feature Importance":
            if hasattr(pipeline, "named_steps") and "regressor" in pipeline.named_steps:
                model = pipeline.named_steps["regressor"]
                if hasattr(model, "feature_importances_"):
                    features = pipeline.named_steps["preprocessor"].get_feature_names_out()
                    imp_df = pd.DataFrame({
                        "Feature": features,
                        "Importance": model.feature_importances_
                    }).sort_values("Importance", ascending=False)
                    fig = px.bar(imp_df.head(20), x="Importance", y="Feature",
                                 orientation="h", title="Top Feature Importances")
                    st.plotly_chart(fig)
                else:
                    st.info("This model does not support feature_importances_. Try SHAP instead.")
        else:
            # Transform data before SHAP
            preprocessor = pipeline.named_steps["preprocessor"]
            X_transformed = preprocessor.transform(X)
            # Convert to dense numeric array
            X_transformed = np.array(X_transformed.todense()) if hasattr(X_transformed, "todense") else np.array(X_transformed)

            # Get the estimator from the pipeline
            estimator = pipeline.named_steps.get("regressor") or pipeline.named_steps.get("classifier")

            # Build SHAP explainer
            explainer = shap.Explainer(estimator, X_transformed)
            shap_values = explainer(X_transformed[:200])

            # Plot SHAP summary with matching feature names
            feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, features=X_transformed[:200], feature_names=feature_names, show=False)
            st.pyplot(fig)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ================================
# ================================
# Section 5: Model Comparison Dashboard
# ================================
elif section == "5. Model Comparison Dashboard":
    st.header("5. Model Comparison Dashboard")
    model_files = {
        "Length of Stay": "LOS_v1.pkl",
        "Total Costs": "Costs_v1.pkl",
        "High Risk Readmission": "Readmission_v1.pkl"
    }
    results = []
    viz_choice = st.radio("Choose visualization type:", ["Feature Importance", "SHAP Summary Plot"])

    for name, file in model_files.items():
        try:
            pipeline = joblib.load(file)
            target_col = {
                "Length of Stay": "length_of_stay",
                "Total Costs": "total_costs",
                "High Risk Readmission": "high_risk_readmission"
            }[name]

            X = apply_feature_engineering(df.copy())
            y = X[target_col]
            X = X.drop(columns=[target_col], errors="ignore")

            preds = pipeline.predict(X)
            if name == "Length of Stay":
                preds = np.exp(preds)

            # Metrics
            if name == "High Risk Readmission":
                results.append({
                    "Model": name,
                    "Accuracy": accuracy_score(y, preds),
                    "Precision": precision_score(y, preds),
                    "Recall": recall_score(y, preds),
                    "F1": f1_score(y, preds)
                })
            else:
                results.append({"Model": name, "R2 Score": r2_score(y, preds)})

            # Visualization
            st.subheader(f"{name} – {viz_choice}")
            if viz_choice == "Feature Importance":
                if "regressor" in pipeline.named_steps:
                    model = pipeline.named_steps["regressor"]
                    if hasattr(model, "feature_importances_"):
                        features = pipeline.named_steps["preprocessor"].get_feature_names_out()
                        imp_df = pd.DataFrame({
                            "Feature": features,
                            "Importance": model.feature_importances_
                        }).sort_values("Importance", ascending=False)
                        fig = px.bar(imp_df.head(20), x="Importance", y="Feature",
                                     orientation="h", title=f"Top Features for {name}")
                        st.plotly_chart(fig)
                    else:
                        st.info(f"{name} does not support feature_importances_. Try SHAP instead.")
            else:
                # Transform data before SHAP
                preprocessor = pipeline.named_steps["preprocessor"]
                X_transformed = preprocessor.transform(X)
                # Convert to dense numeric array
                X_transformed = np.array(X_transformed.todense()) if hasattr(X_transformed, "todense") else np.array(X_transformed)

                # Get estimator
                estimator = pipeline.named_steps.get("regressor") or pipeline.named_steps.get("classifier")

                # Build SHAP explainer
                explainer = shap.Explainer(estimator, X_transformed)
                shap_values = explainer(X_transformed[:200])

                # Plot SHAP summary with feature names
                feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
                fig, ax = plt.subplots()
                shap.summary_plot(shap_values, features=X_transformed[:200], feature_names=feature_names, show=False)
                st.pyplot(fig)

        except Exception as e:
            st.error(f"Failed to evaluate {name}: {e}")

    if results:
        st.subheader("Comparison Table")
        st.dataframe(pd.DataFrame(results))

# ================================
# ================================
# Section 6: User Input Prediction
# ================================
elif section == "6. User Input Prediction":
    st.header("6. Predict Outcomes from User Input")

    # Collect user input
    age = st.number_input("Age", min_value=0, max_value=100, value=50)
    gender = st.selectbox("Gender", ["Male", "Female"])
    race = st.selectbox("Race", df["race"].unique() if "race" in df.columns else ["White", "Black", "Asian", "Other"])
    severity = st.selectbox("Severity of Illness", ["Minor", "Moderate", "Major", "Extreme"])
    health_area = st.selectbox("Health Service Area", df["health_service_area"].unique() if "health_service_area" in df.columns else ["NYC", "Other"])

    if st.button("Predict"):
        try:
            # Create a template row with all required columns
            input_data = df.iloc[0:1].copy()

            # Overwrite with user choices
            # If your dataset uses age_group categories, you may need to map age -> age_group
            input_data["age_group"] = str(age)
            input_data["gender"] = gender
            input_data["race"] = race
            input_data["apr_severity_of_illness_description"] = severity
            input_data["health_service_area"] = health_area

            # Apply feature engineering
            input_data = apply_feature_engineering(input_data)

            # Load models
            los_model = joblib.load("LOS_v1.pkl")
            cost_model = joblib.load("Costs_v1.pkl")
            readmission_model = joblib.load("Readmission_v1.pkl")

            # Predictions
            pred_los = np.exp(los_model.predict(input_data))[0]
            pred_costs = cost_model.predict(input_data)[0]
            pred_readmission = readmission_model.predict(input_data)[0]

            st.success(f"Predicted Length of Stay: {pred_los:.2f} days")
            st.success(f"Predicted Total Costs: ${pred_costs:,.2f}")
            st.success(f"High Risk Readmission: {'Yes' if pred_readmission == 1 else 'No'}")

            # --- SHAP Explanations ---
            st.subheader("Why did the model predict this?")

            for model_name, model in [("Length of Stay", los_model),
                                      ("Total Costs", cost_model),
                                      ("Readmission Risk", readmission_model)]:
                st.write(f"{model_name} Explanation")
                preprocessor = model.named_steps["preprocessor"]
                X_transformed = preprocessor.transform(input_data)
                X_transformed = np.array(X_transformed.todense()) if hasattr(X_transformed, "todense") else np.array(X_transformed)
                estimator = model.named_steps.get("regressor") or model.named_steps.get("classifier")
                explainer = shap.Explainer(estimator, X_transformed)
                shap_values = explainer(X_transformed)
                fig, ax = plt.subplots()
                shap.waterfall_plot(shap_values[0], show=False)
                st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
