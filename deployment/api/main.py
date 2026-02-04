"""
FastAPI REST API for Renewable Energy Forecasting

Provides endpoints for:
- Real-time energy predictions
- Optimization recommendations
- Facility monitoring
- Model inference
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import numpy as np
import pandas as pd
from datetime import datetime
import os
import sys
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data_preprocessing.preprocessor import EnergyDataPreprocessor
from src.model_training.tensorflow_model import TensorFlowTrainer, create_model as create_tf_model
from src.model_training.pytorch_model import PyTorchTrainer, create_model as create_pt_model
from src.rag_system.rag_engine import RAGEngine

app = FastAPI(
    title="Renewable Energy Forecasting API",
    description="API for solar energy production forecasting and optimization",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and preprocessors
tf_model = None
pt_model = None
preprocessor = None
rag_engine = None
model_loaded = False


class PredictionRequest(BaseModel):
    """Request model for predictions"""
    facility_id: str = Field(..., description="Facility identifier")
    sequence_data: List[List[float]] = Field(..., description="Input sequence data (sequence_length x num_features)")
    model_type: str = Field(default="tensorflow", description="Model type: 'tensorflow' or 'pytorch'")


class RecommendationRequest(BaseModel):
    """Request model for recommendations"""
    facility_id: str = Field(..., description="Facility identifier")
    current_metrics: Dict = Field(..., description="Current facility metrics")
    facility_data: Optional[Dict] = Field(default=None, description="Facility metadata")


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions"""
    predictions: List[PredictionRequest] = Field(..., description="List of prediction requests")


@app.on_event("startup")
async def startup_event():
    """Load models and initialize components on startup"""
    global tf_model, pt_model, preprocessor, rag_engine, model_loaded
    
    print("Initializing API components...")
    
    # Initialize preprocessor
    preprocessor = EnergyDataPreprocessor(
        target_column='ac_power_mw',
        sequence_length=24,
        forecast_horizon=24
    )
    
    # Initialize RAG engine
    rag_engine = RAGEngine(vector_store_type='faiss', llm_provider='local')
    
    # Try to load models (if they exist)
    model_dir = os.path.join(os.path.dirname(__file__), '../../models/saved_models')
    
    # Load TensorFlow model if available
    tf_model_path = os.path.join(model_dir, 'lstm_forecaster_best.h5')
    if os.path.exists(tf_model_path):
        try:
            import tensorflow as tf
            tf_model = tf.keras.models.load_model(tf_model_path)
            print(f"Loaded TensorFlow model from {tf_model_path}")
        except Exception as e:
            print(f"Could not load TensorFlow model: {e}")
    
    # Load PyTorch model if available
    pt_model_path = os.path.join(model_dir, 'transformer_forecaster_best.pt')
    if os.path.exists(pt_model_path):
        try:
            import torch
            pt_model = create_pt_model('transformer', input_dim=20, forecast_horizon=24)
            checkpoint = torch.load(pt_model_path, map_location='cpu')
            pt_model.load_state_dict(checkpoint['model_state_dict'])
            pt_model.eval()
            print(f"Loaded PyTorch model from {pt_model_path}")
        except Exception as e:
            print(f"Could not load PyTorch model: {e}")
    
    model_loaded = True
    print("API initialization complete!")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Renewable Energy Forecasting API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "recommend": "/recommend",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": model_loaded,
        "tensorflow_available": tf_model is not None,
        "pytorch_available": pt_model is not None,
        "rag_available": rag_engine is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict")
async def predict(request: PredictionRequest):
    """
    Predict energy output for the next 24 hours
    
    Args:
        request: PredictionRequest with sequence data
    
    Returns:
        Prediction results with forecasted values
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Convert to numpy array
        sequence_array = np.array(request.sequence_data)
        
        # Validate shape
        if len(sequence_array.shape) != 2:
            raise ValueError("Sequence data must be 2D (sequence_length x features)")
        
        # Add batch dimension
        X = np.expand_dims(sequence_array, axis=0)
        
        # Make prediction based on model type
        if request.model_type.lower() == "tensorflow" and tf_model is not None:
            prediction = tf_model.predict(X, verbose=0)[0]
        elif request.model_type.lower() == "pytorch" and pt_model is not None:
            import torch
            X_tensor = torch.FloatTensor(X)
            with torch.no_grad():
                prediction = pt_model(X_tensor).numpy()[0]
        else:
            # Fallback: simple baseline prediction
            print(f"Warning: Model {request.model_type} not available, using baseline")
            prediction = np.mean(sequence_array[:, 0] if sequence_array.shape[1] > 0 else [0]) * np.ones(24)
        
        # Generate timestamps for forecast
        forecast_timestamps = pd.date_range(
            start=datetime.now(),
            periods=24,
            freq='H'
        ).strftime('%Y-%m-%d %H:%M:%S').tolist()
        
        return {
            "facility_id": request.facility_id,
            "model_type": request.model_type,
            "forecast_horizon": 24,
            "predictions": prediction.tolist(),
            "timestamps": forecast_timestamps,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "mean": float(np.mean(prediction)),
                "max": float(np.max(prediction)),
                "min": float(np.min(prediction)),
                "std": float(np.std(prediction))
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch")
async def batch_predict(request: BatchPredictionRequest):
    """
    Batch prediction endpoint for multiple facilities
    
    Args:
        request: BatchPredictionRequest with multiple prediction requests
    
    Returns:
        List of prediction results
    """
    results = []
    
    for pred_request in request.predictions:
        try:
            result = await predict(pred_request)
            results.append(result)
        except Exception as e:
            results.append({
                "facility_id": pred_request.facility_id,
                "error": str(e)
            })
    
    return {
        "batch_size": len(request.predictions),
        "results": results,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/recommend")
async def get_recommendations(request: RecommendationRequest):
    """
    Get optimization recommendations for a facility
    
    Args:
        request: RecommendationRequest with facility metrics
    
    Returns:
        Optimization recommendations
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not available")
    
    try:
        facility_data = request.facility_data or {"facility_id": request.facility_id}
        facility_data["facility_id"] = request.facility_id
        
        recommendation = rag_engine.generate_recommendation(
            facility_data,
            request.current_metrics
        )
        
        return recommendation
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Recommendation error: {str(e)}")


@app.get("/facilities")
async def list_facilities():
    """List all available facilities"""
    # This would typically query a database
    # For now, return example facilities
    return {
        "facilities": [
            {"id": f"FACILITY_{i:02d}", "capacity_mw": 5 + 10 * np.random.rand()}
            for i in range(1, 13)
        ],
        "count": 12
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
