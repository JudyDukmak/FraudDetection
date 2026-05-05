from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import List

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting credit card fraud using machine learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
try:
    model = joblib.load("models/model.joblib")
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    model = None

class PredictionRequest(BaseModel):
    features: List[float] = Field(
        ...,
        min_items=30,
        max_items=30,
        description="List of 30 transaction features (V1-V28, Amount, Time)"
    )

    class Config:
        schema_extra = {
            "example": {
                "features": [
                    -1.3598071336738, -0.0727811733098497, 2.53634673796914,
                    1.37815522427443, -0.338320769942518, 0.462387777762292,
                    0.239598554061257, 0.0986979012610507, 0.363786969611213,
                    0.0907941719789316, -0.551599533260813, -0.617800855762348,
                    -0.991389847235408, -0.311169353699879, 1.46817697209427,
                    -0.470400525259478, 0.207971241929242, 0.0257905801985591,
                    0.403992960255733, 0.251412098239705, -0.018306777944153,
                    0.277837575558899, -0.110473910188767, 0.0669280749146731,
                    0.128539358273528, -0.189114843888824, 0.133558376740387,
                    -0.0210530534538215, 149.62, 0.0
                ]
            }
        }

class PredictionResponse(BaseModel):
    prediction: int
    label: str
    confidence: float
    probability_fraud: float
    probability_legitimate: float

@app.get("/")
def home():
    """Health check endpoint"""
    return {
        "message": "Credit Card Fraud Detection API is running",
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/health")
def health_check():
    """Detailed health check"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "status": "healthy",
        "model_status": "loaded",
        "api_version": "1.0.0"
    }

THRESHOLD = 0.3 

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        X = np.array(request.features).reshape(1, -1)

        probs = model.predict_proba(X)[0]
        prob_legitimate = float(probs[0])
        prob_fraud = float(probs[1])

        # ---- threshold logic ----
        prediction = 1 if prob_fraud >= THRESHOLD else 0

        confidence = prob_fraud if prediction == 1 else prob_legitimate

        return PredictionResponse(
            prediction=prediction,
            label="🚨 FRAUD" if prediction == 1 else "✅ LEGITIMATE",
            confidence=round(confidence, 4),
            probability_fraud=round(prob_fraud, 4),
            probability_legitimate=round(prob_legitimate, 4)
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    

@app.get("/model-info")
def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        return {
            "model_type": str(type(model).__name__),
            "n_features": model.n_features_in_,
            "classes": model.classes_.tolist(),
            "feature_importances_shape": model.feature_importances_.shape if hasattr(model, 'feature_importances_') else None
        }
    except Exception as e:
        return {"error": f"Could not get model info: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)