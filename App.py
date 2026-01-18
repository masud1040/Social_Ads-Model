# Gradio App
import gradio as gr
import pandas as pd
import pickle

# Load the trained model 
with open("final_model.pkl", "rb") as f:
    model = pickle.load(f)

#  Prediction function
def predict_purchase(gender, age, salary):
    input_df = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "EstimatedSalary": salary
    }])
    
    prediction = model.predict(input_df)[0]
    
    if prediction == 1:
        return "Purchased"
    else:
        return "Not Purchased"

#  Gradio Interface
app = gr.Interface(
    fn=predict_purchase,
    inputs=[
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Slider(18, 60, step=1, label="Age"),
        gr.Slider(15000, 150000, step=1000, label="Estimated Salary")
    ],
    outputs="text",
    title="Social Network Ads Purchase Prediction",
    description="Predict whether a user will purchase a product based on demographic data."
)

app.launch(share=True)
