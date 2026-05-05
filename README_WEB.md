# 🚀 Web Interface for Credit Card Fraud Detection

This project includes both a **FastAPI backend** and **Streamlit frontend** for easy fraud detection.

## 📋 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Web Interface
```bash
python run_web.py
```

This will:
- ✅ Start FastAPI backend on port 8000
- ✅ Start Streamlit frontend on port 8501
- 🌐 Automatically open browser to Streamlit app

### Alternative: Run Separately

**Terminal 1 - Start API:**
```bash
uvicorn api:app --reload
# API available at: http://127.0.0.1:8000
# API docs at: http://127.0.0.1:8000/docs
```

**Terminal 2 - Start Streamlit:**
```bash
streamlit run app.py
# App available at: http://localhost:8501
```

## 🎨 Streamlit App Features

### Single Prediction Mode
- 📊 **Organized Input Fields**: Features grouped in columns (V1-V10, V11-V20, V21-V28 + Amount/Time)
- 🎯 **Real-time Validation**: Checks API connectivity
- 📈 **Detailed Results**: Shows prediction, confidence, and probability scores
- 💡 **Smart Insights**: Provides analysis based on prediction results
- 📋 **Example Data**: Load sample transaction data for testing

### Batch Prediction Mode
- 📁 **CSV Upload**: Process multiple transactions at once
- 📊 **Progress Tracking**: Real-time progress bar during analysis
- 📈 **Summary Statistics**: Fraud count, total transactions, fraud rate
- 📥 **Download Results**: Export analysis results as CSV
- 🔍 **Detailed Table**: View all predictions with confidence scores

### User Experience
- 🎨 **Modern UI**: Clean, professional interface with custom styling
- 🔄 **API Status**: Real-time connection monitoring
- ⚡ **Fast Processing**: Optimized for quick predictions
- 📱 **Responsive**: Works on different screen sizes
- 🛡️ **Error Handling**: Graceful error messages and recovery

## 🔧 FastAPI Backend Features

### Endpoints

#### `GET /`
Health check endpoint
```json
{
  "message": "Credit Card Fraud Detection API is running",
  "status": "healthy",
  "model_loaded": true
}
```

#### `GET /health`
Detailed health check
```json
{
  "status": "healthy",
  "model_status": "loaded",
  "api_version": "1.0.0"
}
```

#### `POST /predict`
Make fraud prediction
```json
// Request
{
  "features": [1.23, -0.45, 2.34, ...]  // 30 features
}

// Response
{
  "prediction": 1,
  "label": "🚨 FRAUD",
  "confidence": 0.9234,
  "probability_fraud": 0.9234,
  "probability_legitimate": 0.0766
}
```

#### `GET /model-info`
Get model information
```json
{
  "model_type": "RandomForestClassifier",
  "n_features": 30,
  "classes": [0, 1],
  "feature_importances_shape": [30]
}
```

### Features
- ✅ **Input Validation**: Pydantic models with proper constraints
- 🔒 **Error Handling**: Comprehensive exception handling
- 📚 **Auto Documentation**: Interactive API docs at `/docs`
- 🌐 **CORS Support**: Ready for web applications
- 📊 **Model Metadata**: Access to model information
- ⚡ **Fast Processing**: Optimized for real-time predictions

## 🏗️ Architecture

```
┌─────────────────┐    HTTP     ┌─────────────────┐
│   Streamlit     │ ──────────► │     FastAPI     │
│   Frontend      │             │    Backend      │
│   (Port 8501)   │             │   (Port 8000)   │
└─────────────────┘             └─────────────────┘
                                   │
                                   ▼
                            ┌─────────────────┐
                            │   ML Model      │
                            │ (model.joblib)  │
                            └─────────────────┘
```

## 📊 Usage Examples

### Single Transaction Analysis
1. Open Streamlit app: http://localhost:8501
2. Click "📋 Load Example Data" for testing
3. Click "🔮 Analyze Transaction"
4. View detailed results with confidence scores

### Batch Analysis
1. Prepare CSV with 30 columns (transaction features)
2. Upload file in "Batch Prediction" mode
3. Click "🔍 Analyze All Transactions"
4. Download results as CSV

### API Usage (Python)
```python
import requests

# Single prediction
response = requests.post("http://127.0.0.1:8000/predict", json={
    "features": [1.23, -0.45, 2.34, ...]  # 30 features
})
result = response.json()
print(f"Prediction: {result['label']}")
```

## 🔧 Configuration

### API Configuration
- **Host**: 127.0.0.1 (localhost)
- **Port**: 8000
- **Model Path**: models/model.joblib
- **CORS**: Enabled for all origins

### Streamlit Configuration
- **Host**: 127.0.0.1 (localhost)
- **Port**: 8501
- **Theme**: Custom styling
- **Layout**: Wide layout with sidebar

## 🚨 Troubleshooting

### API Not Connected
- Ensure `uvicorn api:app --reload` is running
- Check port 8000 is not blocked
- Verify model file exists: `models/model.joblib`

### Model Not Loaded
- Run the ML pipeline first: `dvc repro`
- Check model file exists and is valid
- Restart the API server

### Port Conflicts
- Change ports in configuration if needed
- API: Modify `uvicorn` command
- Streamlit: Use `--server.port` parameter

## 📈 Performance

- **Single Prediction**: < 100ms
- **Batch Processing**: Scales with file size
- **Memory Usage**: ~200MB (model + dependencies)
- **Concurrent Users**: Supports multiple simultaneous requests

## 🔒 Security Notes

- API includes CORS for web access
- Input validation prevents malformed requests
- Model predictions are read-only
- No authentication implemented (add as needed)

---

**Ready to detect fraud?** Run `python run_web.py` and start analyzing transactions! 🎯