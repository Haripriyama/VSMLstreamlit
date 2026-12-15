import streamlit as st
import pandas as pd
import joblib

#page configuration
st.set_page_config(
    page_title="Employee Burnout Prediction",
    page_icon="🤦‍♂️",
    layout="centered"
    )


#load model and encoders

model=joblib.load("burnout_model.pkl")
encoders=joblib.load("encoders.pkl")


#Custom CSS

st.markdown("""
<style>

.stApp{
background: #b8d0e6;
}

[data-testid="stMarkdownContainer"] h1{
color:#211e1e;
text-align:center;

}

/*subheadings*/


[data-testid="stMarkdownContainer"] h3{ 
color:#2e2828;
}

/*Button*/

div.stButton>button{
background-color:#0840bd;
color:white;
border-radius:10px;
height:50px;
width:100%;
transition:0.3s;
}

/*hover effect*/


div.stButton>button:hover{
background:#cc2146;
transform:scale(1.02);
}



.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}
</style>

""",
unsafe_allow_html=True
)

#Title 

st.title("🥱Employee Burnout Prediction ")

st.markdown(
"""
This application uses a **Random Forest Regression model** to estimate an employee's **Burn Rate** 
based on selected workplace and employee - related factors.

"""
)

with st.expander("🛈 About this application"):

    st.write("""
    **What is Burn Rate?**

    Burn Rate is a numerical measure representing the level
    of burnout experienced by an employee.

    **The model uses the following factors:**

    - Gender
    - Company Type
    - WFH Setup Availability
    - Designation Level
    - Resource Allocation
    - Mental Fatigue Score

    **Risk interpretation used in this application:**

    - 🟢 Below 0.33 → Low Risk
    - 🟡 0.33 to below 0.66 → Medium Risk
    - 🔴 0.66 and above → High Risk

    These thresholds are used only to make the numerical
    prediction easier to interpret.
    """)


st.divider()

#input Section
left,right = st.columns(2)

#left column
with left:

    st.subheader("👤 Employee Information")
#user input
    gender=st.selectbox(
    "Gender",["Male","Female"])

    company_type=st.selectbox(
    "Company Type",["Product","Service"]
)

    wfh=st.selectbox(
    "WFH Setup Available",["Yes","No"]
)

with right:
  st.subheader("📊 Work Information")
  designation = st.selectbox(
    "Designation",
    [0,1,2,3,4,5]
)


resource=st.slider(
    "Resource Allocation",
        min_value=1,
        max_value=10,
        value=5
)

fatigue=st.slider("Mental Fatigue Score",
        min_value=0.0,
        max_value=10.0,
        value=5.0,
        step=1.0
        )

st.divider()

#predict button


#predict=st.button("Predict Button")

if st.button(" 🔎Predict Burnout "):

    gender=encoders["Gender"].transform([gender])[0]
    company=encoders["Company Type"].transform([company_type])[0]
    wfh=encoders["WFH Setup Available"].transform([wfh])[0]


    input_df=pd.DataFrame([[gender,        
                            company,
                            wfh,
                            designation,
                            resource,
                            fatigue]],

                          columns=["Gender",
                          "Company Type",
                          "WFH Setup Available",
                          "Designation",
                          "Resource Allocation",
                          "Mental Fatigue Score"]
                          )
#Make prediction
    prediction=model.predict(input_df)[0]

    progress = max(
        0.0,
        min(float(prediction), 1.0)
    )

    st.divider()
    st.subheader("📈 Prediction Result")

    st.metric(
        label="Predicted Burn Rate",
        value=f"{prediction:.2f}"
    )

    st.progress((progress))

#risk classification
    if prediction < 0.33:

        st.success("🟢 Low Burnout Risk")

    elif prediction < 0.66:

        st.warning("🟡 Medium Burnout Risk")

    else:

        st.error("🔴 High Burnout Risk")

    st.info(
        f"""
        The model estimates a Burn Rate of
        **{prediction:.2f}** for the provided employee details.

        This prediction is an estimate produced by the
        trained machine learning model and should be used
        as an analytical indicator rather than a definitive
        assessment of an employee.
        """
    )


st.divider()

st.caption("Developed using Python • Streamlit • Scikit-learn • Random Forest")
    