# Setup Guide

Step-by-step installation instructions for the Kalshi Weather Predictor.

> **⚠️ IMPORTANT**: We predict on Denver markets which **do not exist in Kalshi's demo API**, so you need to use the **live API with real credentials**. If you don't want to set this up with your own Kalshi account, refer to the video links in README.md to see how the model works on a live Kalshi account placing real trades.

> **📝 NOTE**: All trained models are already included in the repository. Sections 4-5 (data collection and model training) are **[OPTIONAL]**—only run them if you're curious about how the models were created and want to re-train them yourself. **The only required steps are: 1-3 (environment setup), 6 (verify installation), and 7-9 (running the system).**

---

## Prerequisites

- **Python**: 3.8 or higher
- **Node.js**: 18+ (for frontend dashboard)
- **Git**: For cloning the repository

---

## 1. Clone the Repository ✅ REQUIRED

```bash
git clone https://github.com/your-username/kalshi_weather.git
cd kalshi_weather
```

---

## 2. Python Environment Setup ✅ REQUIRED

### Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# or
.\venv\Scripts\activate   # Windows
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:

- `pandas`, `numpy` - Data processing
- `xgboost`, `scikit-learn` - ML models
- `torch` - PyTorch for Transformer
- `requests`, `httpx` - API clients
- `fastapi`, `uvicorn` - Backend API
- `python-dotenv` - Environment management

---

## 3. Environment Configuration ✅ REQUIRED

### Create `.env` File

Create a `.env` file in the project root:

```bash
# Kalshi API Credentials (REQUIRED for live trading)
KALSHI_API_KEY=your_api_key_here
KALSHI_PRIVATE_KEY_PATH=kalshi_trading/kalshi-bot/secrets/private_key.pem

# Dashboard Backend (for local mode)
API_MODE=local
JWT_SECRET=your-secure-secret-key
CORS_ORIGINS=http://localhost:3000

# Local Mode Users (optional - for dashboard auth)
USER_1_USERNAME=admin
USER_1_PASSWORD=your_password
USER_1_KALSHI_API_KEY=your_api_key
USER_1_KALSHI_PRIVATE_KEY_PATH=kalshi_trading/kalshi-bot/secrets/private_key.pem
```

### Kalshi API Key Setup

1. Log in to [Kalshi](https://kalshi.com)
2. Go to Settings → API Keys
3. Create a new API key
4. Download the private key to `kalshi_trading/kalshi-bot/secrets/private_key.pem`
5. Make sure to deposit money into your portfolio

---

## 4. [OPTIONAL] Data Collection

> **You can skip this section.** Pre-collected training data is already included in the `data/` directory.

### Collect Historical Weather Data

```bash
# Collect 30 years of NOAA data (run once)
python collect_data.py --years 30
```

### Collect Enhanced Training Data

```bash
python enhanced_model_with_forecasting/enhanced_forecast_collector.py
```

Data is saved to `data/` directory.

---

## 5. [OPTIONAL] Model Training

> **You can skip this section.** Pre-trained models are already included in `outputs/` and `ensemble/` directories. Only run these if you want to re-train the models yourself or are curious about the training process.

### Train Enhanced XGBoost

```bash
python train.py --data data/raw_weather_data.csv --model xgboost
```

Model saved to `outputs/`.

### Train Temporal Transformer (with Optuna)

```bash
cd temporal_transformer
python train_with_optuna.py --n_trials 50
cd ..
```

Hyperparameter optimization takes ~12 minutes on Apple Silicon.

### Train Ensemble

```bash
# Generate base model predictions
python ensemble/generate_predictions.py

# Train and evaluate ensembles
python ensemble/train_ensemble.py
```

Best ensemble saved to `ensemble/best_ensemble.pkl`.

---

## 6. [OPTIONAL] Verify Installation

### Test Prediction

```bash
python kalshi_trading/scripts/predict_today.py
```

Expected output:

```
📈 Prediction for 2024-12-08:
   Ensemble μ = 46.6°F
   Ensemble σ = 2.3°F
```

---

## 7. [OPTIONAL] Trading Bot Setup

### Navigate to Bot Directory

```bash
cd kalshi_trading/kalshi-bot
```

### Create Bot Environment

```bash
# Create .env file for the bot
cat > .env << EOF
KALSHI_API_KEY=your_api_key
KALSHI_PRIVATE_KEY_PATH=secrets/private_key.pem
EOF
```

### Run the Bot

```bash
# For production trading
python simple_weather_main.py
```

**Bot Operations:**

- Runs prediction at 11 AM daily
- Places bets with Kelly criterion sizing
- Monitors temperature every 5 minutes
- Auto-exits positions when outcomes become certain

---

## 8. Dashboard Backend Setup ✅ REQUIRED

### Navigate to Backend Directory

```bash
cd kalshi_trading/kalshi-bot/dashboard_backend
```

### Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### Run the Backend

```bash
cd kalshi_trading/kalshi-bot/dashboard_backend
python main.py
```

Backend runs at `http://localhost:8000`.

---

## 9. Frontend Dashboard Setup ✅ REQUIRED

### Navigate to Frontend Directory

```bash
cd frontend_dashboard
```

### Install Dependencies

```bash
npm install
```

### Run Development Server

```bash
npm run dev
```

Frontend runs at `http://localhost:3000`.

---

## Project Structure Overview

```
kalshi_weather/
├── data/                    # Training data
├── ensemble/                # Ensemble models
├── temporal_transformer/    # Transformer model
├── kalshi_trading/
│   └── kalshi-bot/
│       ├── src/            # Bot core code
│       ├── dashboard_backend/  # FastAPI backend
│       └── frontend_data/  # Live bot data
├── frontend_dashboard/      # Next.js dashboard
├── outputs/                 # Trained models
└── requirements.txt         # Python dependencies
```

---

## Quick Command Reference

| Task              | Command                                                            |
| ----------------- | ------------------------------------------------------------------ |
| Collect data      | `python collect_data.py --years 30`                                |
| Train XGBoost     | `python train.py --model xgboost`                                  |
| Train Transformer | `cd temporal_transformer && python train_with_optuna.py`           |
| Train Ensemble    | `python ensemble/train_ensemble.py`                                |
| Test Prediction   | `python kalshi_trading/scripts/predict_today.py`                   |
| Run Bot           | `cd kalshi_trading/kalshi-bot && python simple_weather_main.py`    |
| Run Backend       | `cd kalshi_trading/kalshi-bot/dashboard_backend && python main.py` |
| Run Frontend      | `cd frontend_dashboard && npm run dev`                             |

---

## Troubleshooting

### Python Import Errors

Ensure virtual environment is activated:

```bash
source venv/bin/activate
```

### Missing API Credentials

Check `.env` file exists and contains valid Kalshi credentials.

### Prediction Fails

- Verify trained models exist in `outputs/` and `ensemble/`
- Check network connectivity for weather API access

### Frontend Won't Start

Ensure Node.js 18+ is installed:

```bash
node --version
```

---

For additional documentation, see:

- `README.md` - Project overview and performance metrics
- `kalshi_trading/SIMPLE_BOT_README.md` - Bot configuration details
- `ensemble/USAGE.md` - Ensemble model usage
