import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel,Field
app=FastAPI(title="iris Prediction API")
#Load trained model
with open("iris_model.pkl","rb") as file:
  model=pickle.load(file)
  #input validation
class irisInput(BaseModel):
  sepal_length:float=Field(gt=0)
  sepal_width:float=Field(gt=0)
  petal_length:float=Field(gt=0)
  petal_width:float=Field(=0)
flower_names=["Setosa", "Versicolor", "Virginica"]
#prediction endopoint
@app.post("/pridict")
def predict_flower(data:irisInput):
  imput_data=np.array([[
    data.sepal_length,
    data.sepal_width,
    data.petal_length,
    data.petal_width
  ]])
  prediction=model.predict(input_data)[0]
  probabiliyies=model.predict_prob(input_data)[0]
  return{
    "prediction":flower_names[int(prediction)],
    "class_number":int(prediction),
    "confidence":round(float(max(probabilities)),4)
  }
@app.get("/")
def home():
  return{"message":"iris API is running:}
  
