import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle

app = FastAPI()

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


# Input schema
class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of neighbourhood")
    HouseAge: float = Field(ge=0, description="Median house age in block group")
    AveRooms: float = Field(gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(gt=0, description="Average number of bedrooms per household")
    Population: float = Field(gt=0, description="Block group population")
    AveOccup: float = Field(gt=0, description="Average number of household members")
    Latitude: float = Field(ge=32, le=42, description="Block group latitude")
    Longitude: float = Field(ge=-125, le=-114, description="Block group longitude")


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "California House Price Prediction API",
        "status": "running",
        "endpoint": "Send POST request to /predict"
    }


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "Random Forest Regressor",
        "features": 8,
        "avg_error": "$39,000"
    }


# Prediction endpoint
@app.post("/predict")
def predict(house: HouseFeatures):
    try:

        input_data = pd.DataFrame([
            {
                "MedInc": house.MedInc,
                "HouseAge": house.HouseAge,
                "AveRooms": house.AveRooms,
                "AveBedrms": house.AveBedrms,
                "Population": house.Population,
                "AveOccup": house.AveOccup,
                "Latitude": house.Latitude,
                "Longitude": house.Longitude
            }
        ])

        predicted = model.predict(input_data)[0]

        # California housing dataset target is in units of $100,000
        price_usd = predicted * 100000

        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_short": f"${predicted:.2f} hundred thousand",
            "confidence_range": f"${price_usd - 39000:,.0f} to ${price_usd + 39000:,.0f}"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )