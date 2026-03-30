import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("Predictive Factory AI")
st.success("🟢 Smart Factory Monitoring System Active")

# Load dataset
data = pd.read_csv("machine_data.csv")

st.write("Total Machines in Dataset:", len(data))

st.subheader("Machine Failure Distribution")
failure_counts = data['Machine failure'].value_counts()
st.bar_chart(failure_counts)

# Features and target
X = data[['Air temperature [K]',
          'Process temperature [K]',
          'Rotational speed [rpm]',
          'Torque [Nm]',
          'Tool wear [min]']]

y = data['Machine failure']

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

from sklearn.metrics import accuracy_score

predictions = model.predict(X)
accuracy = accuracy_score(y, predictions)

st.write("Model Accuracy:", round(accuracy*100,2), "%")

st.write("Enter Machine Sensor Values")

air_temp = st.number_input("Air Temperature [K]")
process_temp = st.number_input("Process Temperature [K]")
speed = st.number_input("Rotational Speed [rpm]")
torque = st.number_input("Torque [Nm]")
wear = st.number_input("Tool Wear [min]")

if st.button("Predict Machine Status"):
    
    input_data = [[air_temp, process_temp, speed, torque, wear]]
    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠ High Risk: Machine Failure Likely")
        st.warning("Recommendation: Immediate Maintenance Required")
    else:
        st.success("✅ Machine Operating Normally")
        st.info("Recommendation: No Action Needed")