#!/usr/bin/env python
# coding: utf-8

# In[3]:


from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model saved successfully!")


# In[11]:


from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Create FastAPI app
app = FastAPI()

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Test prediction (prints result in terminal)
sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(sample)[0]

flowers = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

print("Model Prediction Result:")
print(flowers[prediction])

# Request Schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Home Route
@app.get("/")
def home():
    return {
        "message": "FastAPI ML Prediction API Running"
    }

# Health Route
@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

# Prediction Route
@app.post("/predict")
def predict(data: IrisInput):

    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    pred = model.predict(features)[0]
    prob = max(model.predict_proba(features)[0])

    return {
        "prediction_class": int(pred),
        "prediction_species": flowers[pred],
        "confidence": round(float(prob), 4)
    }


# In[ ]:




