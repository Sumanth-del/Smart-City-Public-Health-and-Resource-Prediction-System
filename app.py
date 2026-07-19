# =========================================================
# SMART CITY PUBLIC HEALTH &
# RESOURCE PREDICTION SYSTEM
# FINAL UPDATED INTERACTIVE DASHBOARD
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =========================================================
# IMPORT XGBOOST
# =========================================================

try:
    from xgboost import XGBClassifier

except:
    st.error(
        "XGBoost not installed.\n\n"
        "Run this command in terminal:\n"
        "pip install xgboost"
    )
    st.stop()

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart City Public Health & Resource Prediction System",
    page_icon="🏥",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right,#0f172a,#111827);
}

h1,h2,h3,h4,p,label {
    color: white !important;
}

header, footer {
    visibility: hidden;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:15px;
    padding:20px;
    border:1px solid #dddddd;
    box-shadow:0px 4px 10px rgba(0,0,0,0.3);
}

[data-testid="stMetricValue"]{
    color:black;
    font-size:28px;
}

[data-testid="stMetricLabel"]{
    color:#333333;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_data():

    path = "dataset/Covid Data.csv"

    if os.path.exists(path):

        df = pd.read_csv(path)

        # Remove invalid values
        df = df.replace(97, np.nan)
        df = df.replace(98, np.nan)
        df = df.replace(99, np.nan)

        # Remove missing values
        df = df.dropna()

        return df.head(5000)

    return None

df = load_data()

# =========================================================
# TITLE
# =========================================================

st.title(
    "🏥 Smart City Public Health & Resource Prediction System"
)

st.write(
    "AI-powered healthcare forecasting, disease prediction, "
    "environmental monitoring, and hospital resource planning dashboard."
)

# =========================================================
# SIDEBAR - HEALTH INPUTS
# =========================================================

st.sidebar.title("🩺 Patient Health Information")

age = st.sidebar.slider(
    "Age",
    1,
    100,
    40
)

diabetes = st.sidebar.selectbox(
    "Diabetes",
    ["No", "Yes"]
)

hypertension = st.sidebar.selectbox(
    "Hypertension",
    ["No", "Yes"]
)

obesity = st.sidebar.selectbox(
    "Obesity",
    ["No", "Yes"]
)

pneumonia = st.sidebar.selectbox(
    "Pneumonia",
    ["No", "Yes"]
)

icu = st.sidebar.selectbox(
    "ICU Required",
    ["No", "Yes"]
)

# =========================================================
# SIDEBAR - WEATHER INPUTS
# =========================================================

st.sidebar.title("🌦️ Environmental Monitoring")

temperature = st.sidebar.slider(
    "Temperature (°C)",
    0,
    50,
    30
)

humidity = st.sidebar.slider(
    "Humidity (%)",
    0,
    100,
    60
)

aqi = st.sidebar.slider(
    "Air Quality Index",
    0,
    500,
    120
)

rainfall = st.sidebar.slider(
    "Rainfall (mm)",
    0,
    300,
    50
)

# =========================================================
# CHECK DATASET
# =========================================================

if df is not None:

    target = 'CLASIFFICATION_FINAL'

    # =====================================================
    # CHECK AVAILABLE FEATURES
    # =====================================================

    possible_features = [

        'AGE',
        'DIABETES',
        'HYPERTENSION',
        'HIPERTENSION',
        'OBESITY',
        'PNEUMONIA',
        'ICU'

    ]

    available_features = [

        col for col in possible_features

        if col in df.columns
    ]

    # =====================================================
    # MODEL DATAFRAME
    # =====================================================

    model_df = df[
        available_features + [target]
    ].copy()

    # Convert target
    model_df[target] = np.where(
        model_df[target] < 4,
        1,
        0
    )

    # =====================================================
    # WEATHER FEATURES
    # =====================================================

    model_df['TEMPERATURE'] = temperature
    model_df['HUMIDITY'] = humidity
    model_df['AQI'] = aqi
    model_df['RAINFALL'] = rainfall

    weather_features = [

        'TEMPERATURE',
        'HUMIDITY',
        'AQI',
        'RAINFALL'

    ]

    final_features = (
        available_features +
        weather_features
    )

    # =====================================================
    # FEATURES & LABELS
    # =====================================================

    X = model_df[final_features]

    y = model_df[target]

    # =====================================================
    # FEATURE SCALING
    # =====================================================

    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    # =====================================================
    # TRAIN TEST SPLIT
    # =====================================================

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=0.2,
        random_state=42

    )

    # =====================================================
    # XGBOOST MODEL
    # =====================================================

    model = XGBClassifier(

        n_estimators=200,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42

    )

    model.fit(X_train, y_train)

    # =====================================================
    # USER INPUT
    # =====================================================

    input_dict = {

        'AGE': [age],

        'DIABETES': [
            1 if diabetes == "Yes" else 2
        ],

        'OBESITY': [
            1 if obesity == "Yes" else 2
        ],

        'PNEUMONIA': [
            1 if pneumonia == "Yes" else 2
        ],

        'ICU': [
            1 if icu == "Yes" else 2
        ],

        'TEMPERATURE': [temperature],

        'HUMIDITY': [humidity],

        'AQI': [aqi],

        'RAINFALL': [rainfall]

    }

    # =====================================================
    # HANDLE HYPERTENSION COLUMN
    # =====================================================

    if 'HYPERTENSION' in final_features:

        input_dict['HYPERTENSION'] = [
            1 if hypertension == "Yes" else 2
        ]

    if 'HIPERTENSION' in final_features:

        input_dict['HIPERTENSION'] = [
            1 if hypertension == "Yes" else 2
        ]

    # =====================================================
    # CREATE INPUT DATAFRAME
    # =====================================================

    input_data = pd.DataFrame(
        input_dict
    )

    input_data = input_data[
        final_features
    ]

    # =====================================================
    # SCALE INPUT
    # =====================================================

    input_scaled = scaler.transform(
        input_data
    )

    # =====================================================
    # PREDICTION
    # =====================================================

    prediction = model.predict(
        input_scaled
    )[0]

    probability = model.predict_proba(
        input_scaled
    )[0][1]

    # =====================================================
    # RISK LEVEL
    # =====================================================

    if probability > 0.80:

        risk_level = "Critical"

    elif probability > 0.60:

        risk_level = "High"

    elif probability > 0.40:

        risk_level = "Moderate"

    else:

        risk_level = "Low"

    # =====================================================
    # RESOURCE ESTIMATION
    # =====================================================

    hospital_beds = int(probability * 100)

    icu_units = int(probability * 30)

    oxygen_units = int(probability * 150)

    emergency_staff = int(probability * 20)

    # =====================================================
    # MAIN METRICS
    # =====================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Disease Risk",
            risk_level
        )

    with col2:

        st.metric(
            "Hospital Beds",
            hospital_beds
        )

    with col3:

        st.metric(
            "ICU Units",
            icu_units
        )

    with col4:

        st.metric(
            "Oxygen Support",
            oxygen_units
        )

    # =====================================================
    # HEALTH CONDITION & PRECAUTIONARY MEASURES
    # =====================================================

    st.divider()

    st.markdown(
        "## 🩺 Health Condition & Precautionary Measures"
    )

    if risk_level == "Critical":

        st.error(
            "🚨 Critical Disease Risk Detected"
        )

        st.markdown("""

### Immediate Precautionary Measures

- Immediate hospitalization required
- Continuous ICU monitoring recommended
- Provide oxygen and emergency medical support
- Avoid polluted environments
- Monitor oxygen and temperature regularly
- Emergency healthcare support required

""")

    elif risk_level == "High":

        st.warning(
            "⚠️ High Disease Risk Detected"
        )

        st.markdown("""

### Recommended Precautionary Measures

- Regular health monitoring required
- Avoid crowded places
- Use masks in polluted environments
- Maintain proper hydration
- Follow medicines regularly
- Visit hospital if symptoms increase

""")

    elif risk_level == "Moderate":

        st.info(
            "ℹ️ Moderate Disease Risk"
        )

        st.markdown("""

### Safety Recommendations

- Maintain healthy food habits
- Exercise regularly
- Monitor health periodically
- Avoid unhealthy lifestyle habits
- Maintain proper hygiene

""")

    else:

        st.success(
            "✅ Stable Health Condition"
        )

        st.markdown("""

### General Health Recommendations

- Maintain balanced diet
- Drink sufficient water
- Follow regular exercise
- Maintain proper sleep
- Attend regular health checkups

""")

    # =====================================================
    # FORECAST TREND
    # =====================================================

    st.markdown(
        "## 📈 Disease Forecast Trend"
    )

    trend_df = pd.DataFrame({

        'Day': [
            'Mon',
            'Tue',
            'Wed',
            'Thu',
            'Fri',
            'Sat',
            'Sun'
        ],

        'Forecast': [

            int(probability * 100) +
            np.random.randint(-5, 10)

            for _ in range(7)

        ]

    })

    fig1 = px.line(

        trend_df,
        x='Day',
        y='Forecast',
        markers=True,
        title='Weekly Disease Forecast'

    )

    fig1.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # =====================================================
    # ENVIRONMENTAL MONITORING
    # =====================================================

    st.markdown(
        "## 🌦️ Environmental Monitoring"
    )

    weather_df = pd.DataFrame({

        'Factor': [
            'Temperature',
            'Humidity',
            'AQI',
            'Rainfall'
        ],

        'Value': [
            temperature,
            humidity,
            aqi,
            rainfall
        ]

    })

    fig2 = px.bar(

        weather_df,
        x='Factor',
        y='Value',
        text='Value',
        title='Environmental Conditions'

    )

    fig2.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # =====================================================
    # RESOURCE MANAGEMENT
    # =====================================================

    st.markdown(
        "## 📦 Healthcare Resource Planning"
    )

    resource_df = pd.DataFrame({

        'Resources': [
            'Hospital Beds',
            'ICU Units',
            'Oxygen Cylinders',
            'Emergency Staff'
        ],

        'Required': [
            hospital_beds,
            icu_units,
            oxygen_units,
            emergency_staff
        ]

    })

    fig3 = px.pie(

        resource_df,
        names='Resources',
        values='Required',
        title='Healthcare Resource Allocation'

    )

    fig3.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

else:

    st.error(
        "Dataset not found.\n"
        "Please check dataset/Covid Data.csv"
    )