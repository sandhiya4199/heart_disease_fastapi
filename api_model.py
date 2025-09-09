from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime
import joblib
import numpy as np
from bson import ObjectId

app = FastAPI(title="Heart Disease Prediction API")

# MongoDB setup
MONGO_URL = "mongodb+srv://kdkr0357_db_user:GSFf01okK0Wl4b2W@cluster-heart.w2erqna.mongodb.net/"
client = AsyncIOMotorClient(MONGO_URL)
db = client["heart_disease_db"]
predictions_collection = db["predictions"]

# Load ML model
model = joblib.load("heart_model.pkl")

# Pydantic model
class PatientData(BaseModel):
    user_id: str
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: int
    slope: int
    ca: int
    thal: int


@app.post("/predict")
async def predict(data: PatientData):
    # Prepare input for the model
    features = [
        data.age, data.sex, data.cp, data.trestbps,
        data.chol, data.fbs, data.restecg,
        data.thalach, data.exang, data.oldpeak, data.slope, data.ca, data.thal
    ]
    prediction = model.predict([features])[0]
    label_map = {0: "Yes", 1: "No"}
    result = label_map.get(prediction, "Unknown")

    # Handle user_id (can be ObjectId or plain string)
    try:
        obj_user_id = ObjectId(data.user_id)
    except:
        obj_user_id = data.user_id  # keep as string if not valid ObjectId

    # Save prediction
    await predictions_collection.insert_one({
        "user_id": obj_user_id,
        "inputs": features,
        "result": result,
        "predicted_at": datetime.utcnow()
    })

    return {"prediction": result}


@app.get("/predictions/{user_id}")
async def get_predictions(user_id: str):
    try:
        obj_user_id = ObjectId(user_id)
    except:
        obj_user_id = user_id  # allow string user_id also

    cursor = predictions_collection.find({"user_id": obj_user_id})
    results = []
    async for doc in cursor:
        results.append({
            "id": str(doc["_id"]),
            "user_id": str(doc["user_id"]),
            "result": doc["result"],
            "predicted_at": doc["predicted_at"].isoformat()  # convert datetime → string
        })

    return {"predictions": results}

#mongodb+srv://kdkr0357_db_user:GSFf01okK0Wl4b2W@cluster-heart.w2erqna.mongodb.net/