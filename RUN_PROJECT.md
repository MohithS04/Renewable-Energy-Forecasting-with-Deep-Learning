# Complete Guide: How to Run the Entire Project

This guide walks you through running all components of the Renewable Energy Forecasting system from start to finish.

## Prerequisites Check

Before starting, ensure you have:
- Python 3.10 or higher (`python3 --version`)
- pip installed
- Git (optional, for cloning)
- Docker and Docker Compose (optional, for containerized deployment)

---

## Method 1: Complete Local Setup (Step-by-Step)

### Step 1: Navigate to Project Directory

```bash
cd "/Users/mohithreddy/Desktop/Realtime Projects/Renewable Energy Forecasting with Deep Learning"
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
# venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt
```

**Note**: This may take 5-10 minutes depending on your internet connection.

### Step 4: Generate Sample Data

```bash
# Generate synthetic IoT sensor data for 12 facilities
python data/download_data.py --source synthetic --output data/raw --num_facilities 12
```

This creates a CSV file: `data/raw/synthetic_iot_sensor_data_12facilities.csv`

**Expected output**: You should see messages about generating data and a summary at the end.

### Step 5: Train Models (Optional but Recommended)

**Quick Training (5 epochs - ~5 minutes):**
```bash
python -m src.model_training.train_pipeline \
    --data data/raw/synthetic_iot_sensor_data_12facilities.csv \
    --framework tensorflow \
    --epochs 5 \
    --batch_size 32
```

**Full Training (50 epochs - ~30-60 minutes):**
```bash
python -m src.model_training.train_pipeline \
    --data data/raw/synthetic_iot_sensor_data_12facilities.csv \
    --framework both \
    --epochs 50 \
    --batch_size 32
```

**What happens**: Models will be saved to `models/saved_models/`

### Step 6: Start the API Server

Open a **new terminal window** and run:

```bash
# Navigate to project directory
cd "/Users/mohithreddy/Desktop/Realtime Projects/Renewable Energy Forecasting with Deep Learning"

# Activate virtual environment
source venv/bin/activate  # Windows: venv\Scripts\activate

# Start FastAPI server
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Expected output**: 
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
INFO:     Started server process
INFO:     Waiting for application startup.
```

**Verify API is running**: Open browser to http://localhost:8000
- You should see: `{"message":"Renewable Energy Forecasting API",...}`
- API Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

### Step 7: Start the Dashboard

Open **another new terminal window** and run:

```bash
# Navigate to project directory
cd "/Users/mohithreddy/Desktop/Realtime Projects/Renewable Energy Forecasting with Deep Learning"

# Activate virtual environment
source venv/bin/activate  # Windows: venv\Scripts\activate

# Start Streamlit dashboard
streamlit run deployment/dashboard/app.py
```

**Expected output**:
```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

**Access Dashboard**: Open browser to http://localhost:8501

---

## Method 2: Docker Deployment (Easiest)

### Step 1: Navigate to Project Directory

```bash
cd "/Users/mohithreddy/Desktop/Realtime Projects/Renewable Energy Forecasting with Deep Learning"
```

### Step 2: Build and Start All Services

```bash
# Build and start API and Dashboard
docker-compose up -d

# View logs
docker-compose logs -f
```

**What happens**:
- Builds Docker images for API and Dashboard
- Starts both services in background
- API available at http://localhost:8000
- Dashboard available at http://localhost:8501

### Step 3: Generate Data (Inside Container or Locally)

**Option A: Generate data locally first:**
```bash
python data/download_data.py --source synthetic --output data/raw --num_facilities 12
```

**Option B: Generate data in container:**
```bash
docker-compose exec api python data/download_data.py --source synthetic --output data/raw --num_facilities 12
```

### Step 4: Train Models (Optional)

```bash
# Train models in the training container
docker-compose run --rm training python -m src.model_training.train_pipeline --framework tensorflow --epochs 5
```

### Step 5: Access Services

- **API**: http://localhost:8000/docs
- **Dashboard**: http://localhost:8501

### Stop Services

```bash
# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

---

## Method 3: Automated Setup Script

```bash
# Make script executable (if not already)
chmod +x scripts/setup.sh

# Run setup script
bash scripts/setup.sh

# This will:
# 1. Create virtual environment
# 2. Install dependencies
# 3. Create directories
# 4. Generate sample data
```

Then follow Steps 6-7 from Method 1 to start API and Dashboard.

---

## Testing the System

### Test 1: API Health Check

```bash
curl http://localhost:8000/health
```

Or visit http://localhost:8000/health in your browser.

### Test 2: Make a Prediction

**Using Python:**
```python
import requests
import numpy as np

# Prepare sample sequence (24 hours x 20 features)
sequence = np.random.randn(24, 20).tolist()

# Make prediction
response = requests.post(
    'http://localhost:8000/predict',
    json={
        'facility_id': 'FACILITY_01',
        'sequence_data': sequence,
        'model_type': 'tensorflow'
    }
)

print(response.json())
```

**Using curl:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "facility_id": "FACILITY_01",
    "sequence_data": [[0.1]*20]*24,
    "model_type": "tensorflow"
  }'
```

### Test 3: Get Recommendations

```python
import requests

response = requests.post(
    'http://localhost:8000/recommend',
    json={
        'facility_id': 'FACILITY_01',
        'current_metrics': {
            'capacity_utilization': 0.12,
            'inverter_health': 0.88,
            'panel_health': 0.82,
            'temp_delta': 18.5,
            'ac_power_mw': 1.26
        }
    }
)

print(response.json()['recommendations'])
```

### Test 4: Use Dashboard

1. Open http://localhost:8501
2. Select a facility from dropdown
3. Click "Generate 24-Hour Forecast"
4. Click "Get Recommendations"

---

## Complete Workflow Summary

Here's the complete workflow in order:

```bash
# 1. Setup
cd "/Users/mohithreddy/Desktop/Realtime Projects/Renewable Energy Forecasting with Deep Learning"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Generate Data
python data/download_data.py --source synthetic --output data/raw --num_facilities 12

# 3. Train Models (Terminal 1)
python -m src.model_training.train_pipeline --framework tensorflow --epochs 10

# 4. Start API (Terminal 2)
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000

# 5. Start Dashboard (Terminal 3)
streamlit run deployment/dashboard/app.py

# 6. Access Services
# - API: http://localhost:8000/docs
# - Dashboard: http://localhost:8501
```

---

## Troubleshooting

### Issue: Port Already in Use

**Solution**: Use different ports
```bash
# API on port 8001
uvicorn deployment.api.main:app --port 8001

# Dashboard on port 8502
streamlit run deployment/dashboard/app.py --server.port 8502
```

### Issue: Models Not Found

**Solution**: The API will work without trained models (uses baseline predictions). To train:
```bash
python -m src.model_training.train_pipeline --framework tensorflow --epochs 5
```

### Issue: Import Errors

**Solution**: Ensure virtual environment is activated and dependencies installed:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue: Data File Not Found

**Solution**: Generate data first:
```bash
python data/download_data.py --source synthetic --output data/raw --num_facilities 12
```

### Issue: Docker Build Fails

**Solution**: Check Docker is running and try:
```bash
docker-compose build --no-cache
```

---

## Quick Reference: All Commands

```bash
# Setup
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Data
python data/download_data.py --source synthetic --output data/raw --num_facilities 12

# Training
python -m src.model_training.train_pipeline --framework both --epochs 50

# API
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000

# Dashboard
streamlit run deployment/dashboard/app.py

# Docker
docker-compose up -d
docker-compose logs -f
docker-compose down
```

---

## Next Steps After Running

1. **Explore the Dashboard**: Try different facilities and time ranges
2. **Test API Endpoints**: Use the interactive docs at http://localhost:8000/docs
3. **Run Notebooks**: Check `notebooks/example_usage.ipynb`
4. **Customize Models**: Modify architectures in `src/model_training/`
5. **Add Your Data**: Update `data/download_data.py` to use your data sources

---

## System Architecture Overview

```
┌─────────────────────────────────────────┐
│  Terminal 1: Training (Optional)        │
│  python -m src.model_training...        │
└─────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────┐
│  Terminal 2: API Server                  │
│  uvicorn deployment.api.main:app         │
│  → http://localhost:8000                 │
└─────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────┐
│  Terminal 3: Dashboard                   │
│  streamlit run deployment/dashboard...  │
│  → http://localhost:8501                │
└─────────────────────────────────────────┘
```

All three components can run simultaneously!

---

**You're all set!** The system is now running and ready to use. ☀️
