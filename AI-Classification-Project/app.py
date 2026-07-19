import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="AI Flower Classification Dashboard",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ---------- Custom CSS ----------

st.markdown("""
<style>

/* Main background */
.stApp{
    background: #0E1117;
    color: #FAFAFA;
}

/* Hide Streamlit Menu & Footer */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Metric Cards */
div[data-testid="metric-container"]{
    background:white;
    border-radius:15px;
    padding:15px;
    box-shadow:0px 3px 12px rgba(0,0,0,0.1);
    border:1px solid #E5E7EB;
}

/* Buttons */
.stButton>button{
    width:100%;
    border-radius:10px;
    height:55px;
    font-size:18px;
    font-weight:bold;
}

/* Dataframe */
[data-testid="stDataFrame"]{
    border-radius:12px;
}
            
            section.main > div {
    padding-top: 1rem;
    padding-bottom: 1rem;
}

</style>
""", unsafe_allow_html=True)
# st.info(
#     "👋 Welcome! Enter flower measurements below and let the trained KNN model predict the flower species."
# )



# ---------------------------
# Title
# ---------------------------
st.markdown("""
<div style="
background:linear-gradient(90deg,#4CAF50,#2196F3);
padding:20px;
border-radius:15px;
text-align:center;
color:white;
">

<h1>🌸 AI Flower Classification Dashboard</h1>

<p>
DecodeLabs AI Internship Project 2
</p>

</div>
""", unsafe_allow_html=True)

st.write("Welcome to Project 2 of DecodeLabs AI Internship.")
st.info(
    "👋 Welcome! Enter flower measurements below and let the trained KNN model predict the flower species."
)
# ---------------------------
# Dashboard Cards
# ---------------------------

# st.subheader("📊 Dashboard Overview")

# col1, col2, col3, col4 = st.columns(4)

# with col1:
#     st.metric(
#         "🎯 Accuracy",
#         f"{accuracy*100:.2f}%"
#     )

# with col2:
#     st.metric(
#         "📊 Samples",
#         len(df)
#     )

# with col3:
#     st.metric(
#         "🌸 Classes",
#         len(iris.target_names)
#     )

# with col4:
#     st.metric(
#         "🤖 Model",
#         "KNN"
#     )

# ---------------------------
# Sidebar
# ---------------------------

with st.sidebar:

    st.title("🤖 AI Dashboard")

    st.markdown("---")

    st.subheader("📊 Model")

    st.write("Algorithm : K-Nearest Neighbors")

    st.write("Dataset : Iris")

    st.markdown("---")

    st.subheader("🌸 Flower Classes")

    st.write("🌼 Setosa")

    st.write("🌸 Versicolor")

    st.write("🌺 Virginica")

    st.markdown("---")

    st.subheader("👨‍💻 Developer")

    st.write("Mashood Khan")

    st.caption("DecodeLabs AI Internship")

# ---------------------------
# Load Dataset
# ---------------------------
iris = load_iris()

# Convert Dataset to DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add Flower Name Column
df["Flower"] = [
    iris.target_names[i]
    for i in iris.target
]

# Features (Inputs)
X = iris.data

# Target (Outputs)
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create KNN Model
model = KNeighborsClassifier(n_neighbors=3)

# Train Model
model.fit(X_train, y_train)

# Test Model
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
# ---------------------------
# Dashboard Overview
# ---------------------------

st.subheader("📊 Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🎯 Accuracy", f"{accuracy*100:.2f}%")

with col2:
    st.metric("📊 Samples", len(df))

with col3:
    st.metric("🌸 Classes", len(iris.target_names))

with col4:
    st.metric("🤖 Model", "KNN")




# ---------------------------
# Prediction Section
# ---------------------------

st.markdown("---")
st.header("🔍 Flower Prediction")
st.write("Enter the flower measurements below and click **Predict Flower**.")

# col1, col2 = st.columns(2)

# with col1:
#     sepal_length = st.number_input("Sepal Length (cm)", value=5.1)
#     sepal_width = st.number_input("Sepal Width (cm)", value=3.5)

# with col2:
#     petal_length = st.number_input("Petal Length (cm)", value=1.4)
#     petal_width = st.number_input("Petal Width (cm)", value=0.2)

st.header("🔍 Predict Flower")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        value=5.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        value=3.5
    )

with col2:
    petal_length = st.number_input(
        "Petal Length (cm)",
        value=1.4
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        value=0.2
    )

# ---------------------------
# Predict Button
# ---------------------------

if st.button("🔍 Predict Flower"):

    prediction = model.predict([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    flower = iris.target_names[prediction[0]]

    st.markdown("## 🌺 Prediction Result")

    st.markdown(f"""
<div style="
background:#1A1D24;
padding:20px;
border-radius:15px;
box-shadow:0px 4px 12px rgba(0,0,0,0.3);
text-align:center;
margin-top:15px;
color:#FAFAFA;
">

<h2>🌸 {flower.title()}</h2>

<p><b>Prediction Completed Successfully</b></p>

</div>
""", unsafe_allow_html=True)

    if flower == "setosa":
        st.info("Setosa flowers are usually small and have short petals.")

    elif flower == "versicolor":
        st.info("Versicolor flowers have medium-sized petals and are found between Setosa and Virginica.")

    else:
        st.info("Virginica flowers usually have long petals and are the largest Iris species.")


# ---------------------------
# Preview Dataset
# ---------------------------
st.header("📄 Dataset Preview")

st.dataframe(df)
st.header("🤖 Model Performance")

st.success("Model Trained Successfully!")

st.metric(
    label="Accuracy",
    value=f"{accuracy*100:.2f}%"
)



# ---------------------------
# Dataset Information
# ---------------------------
st.header("📊 Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Samples", len(df))

with col2:
    st.metric("Features", len(iris.feature_names))

with col3:
    st.metric("Classes", len(iris.target_names))

st.header("📄 Dataset Preview")

st.dataframe(df)



# ---------------------------
# Feature Names
# ---------------------------
st.header("🌼 Feature Description")


st.write("""
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)
""")

# ---------------------------
# Flower Classes
# ---------------------------
st.header("🌸 Flower Classes")

for flower in iris.target_names:
    st.success(flower.title())

st.markdown("---")

st.caption(
    "🌸 DecodeLabs AI Internship | Project 2 | Developed by Mashood Khan"
)    