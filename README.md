# Kalshi Weather Predictor

An ML-powered agentic trading system that predicts Denver's daily maximum temperature using an ensemble of XGBoost and a custom temporal transformer, then autonomously executes trades on Kalshi prediction markets with Kelly criterion position sizing and real-time risk management.

---

## Table of Contents

- [What It Does](#what-it-does)
- [Quick Start](#quick-start)
- [Video Links](#video-links)
- [Evaluation](#evaluation)
  - [Model Performance](#model-performance-test-set---164-samples)
  - [Uncertainty Quantification](#uncertainty-quantification)
  - [Temporal Transformer Training](#temporal-transformer-training)
  - [Ensemble Method Impact](#ensemble-method-impact)
  - [Agentic Trading System Performance](#agentic-trading-system-performance)
  - [Key Evaluation Insights](#key-evaluation-insights)
- [Individual Contributions](#individual-contributions)

---

## What It Does

This project combines time-series forecasting with automated prediction market trading to profit from weather forecast inefficiencies. We collect multi-source weather data (NOAA, IEM ASOS, OpenMeteo), engineer 40+ features, and train an ensemble of Enhanced XGBoost (MAE: 1.551°F) and a custom temporal transformer (MAE: 1.002°F) optimized via Optuna Bayesian hyperparameter search. The ensemble achieves 1.067°F MAE with improved RMSE (5.46% better) for robust outlier detection—critical for betting. Our agentic system converts continuous forecasts to integer probability mass functions, calculates expected value against market prices, sizes positions using fractional Kelly criterion (2% bankroll cap), and autonomously monitors temperature observations every 5 minutes to exit losing positions when outcomes become certain. The system runs 24/7 with production-grade error handling, logging, monitoring, and state persistence to prevent duplicate trades on restart.

---

## Quick Start

> **⚠️ IMPORTANT**: We predict on Denver markets which **do not exist in Kalshi's demo API**, so you need to use the **live API with real credentials**. If you don't want to set this up with your own Kalshi account, refer to the [video links](#video-links) below to see how the model works on a live Kalshi account placing real trades.

**Note**: All trained models are already included in the repo. The data collection and training scripts are optional—only run them if you're curious about how the models were created. See [setup.md](setup.md) for detailed instructions.

### Required Steps

1. **Set up Python environment**

   ```bash
   python3 -m venv venv
   source venv/bin/activate  # macOS/Linux (Windows: .\venv\Scripts\activate)
   pip install -r requirements.txt
   ```

2. **Configure .env File and Kalshi API credentials**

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

   Get your API key from [Kalshi Settings → API Keys](https://kalshi.com) and save the private key to the path above.

3. **Run the backend**

   ```bash
   cd kalshi_trading/kalshi-bot/dashboard_backend
   python main.py
   ```

4. **Run the frontend** (new terminal)

   ```bash
   cd frontend_dashboard
   npm install
   npm run dev
   ```

5. **Configure and run the bot from the frontend!**

That's it! The bot will now autonomously predict and trade on Denver weather markets.

**For detailed setup instructions, model training, and troubleshooting, see [setup.md](setup.md).**

---

## Video Links

**Project Demo** (3-5 minutes): [Link](https://youtu.be/Dg7c28fBqDc)

**Technical Walkthrough** (5-10 minutes): [Link](https://youtu.be/UJ1dEjLSTJA)

---

## Evaluation

### How the bot trades have performed 12/6 - 12/8:
<img width="905" height="672" alt="image" src="https://github.com/user-attachments/assets/2a891a5b-48f5-4fe7-957a-983ec3d9a442" />


### Model Performance (Test Set - 164 samples)

| Model                 | MAE         | RMSE        | R²         |
| --------------------- | ----------- | ----------- | ---------- |
| Enhanced XGBoost      | 1.551°F     | 1.838°F     | 0.9816     |
| Temporal Transformer  | 1.002°F     | 1.374°F     | 0.9897     |
| **Weighted Ensemble** | **1.067°F** | **1.299°F** | **0.9908** |

**Baseline Comparisons:**

- Historical Average: MAE 9.49°F
- 7-Day Moving Average: MAE 9.03°F
- NWS Forecast Alone: MAE 2.65°F

**Ensemble Trade-off Analysis:**

- MAE: -6.54% vs transformer (slight degradation)
- RMSE: +5.46% vs transformer (significant improvement)
- **Why this matters**: RMSE improvement means better outlier detection, which is critical for betting where large errors are catastrophic

### Uncertainty Quantification

- Mean ensemble σ: 1.347°F
- Median ensemble σ: 1.210°F
- **Impact**: Calibrated uncertainty enables dynamic Kelly sizing (bet more when confident, less when uncertain)

### Temporal Transformer Training

- **Hyperparameter optimization**: 50 Optuna trials with TPE Bayesian sampler
- **Best configuration**:
  - d_model: 64
  - nhead: 4
  - num_encoder_layers: 3
  - dropout: 0.1
  - learning_rate: 0.0029
  - weight_decay: 0.00023
- **Training time**: ~12 minutes on Apple Silicon (MPS GPU)
- **Early stopping**: Patience of 15 epochs prevents overfitting

### Ensemble Method Impact

- **Learned weights**: 50% XGBoost + 50% Transformer (validated via scipy optimization)
- **Complementary strengths**: XGBoost captures non-linear feature interactions, Transformer learns temporal dependencies
- **Uncertainty from model disagreement**: When models disagree, ensemble σ increases (valuable risk signal)

### Agentic Trading System Performance

**Real-world validation example:**

- Bot bought 44 shares at 1¢
- Market settled at 99¢
- **Profit: $43.12 on single trade** (4,312% ROI)

**System Reliability Metrics:**

- Uptime: 24/7 autonomous operation
- Error recovery: 100% (never requires manual intervention)
- State persistence: Prevents duplicate trades on restart
- Monitoring frequency: Temperature every 5 min, portfolio MTM every 15 min

**Risk Management:**

- Kelly criterion with 50% fractional sizing
- Hard cap: 2% bankroll per trade
- Autonomous exit when position becomes certain loss
- Take-profit at entry + 15¢ (configurable)

### Key Evaluation Insights

1. **Ensemble outperforms on RMSE** (1.299 vs 1.374) despite slightly higher MAE—critical for betting where tail risk matters more than average error

2. **Integer PMF enables simulation evaluation**: Converting continuous forecast to discrete probabilities allows simulation-based evaluation of betting strategy

3. **Production-grade deployment**: 4+ production considerations (error handling, logging, monitoring, state persistence, rate limiting) ensure reliable 24/7 operation

4. **Temporal transformer achieves 35% MAE improvement** over Enhanced XGBoost (1.002 vs 1.551), demonstrating value of sequence modeling for time-series forecasting

5. **Feature engineering impact**: 40+ engineered features (cyclical encodings, polynomial features, rolling windows, lagged features) contribute to XGBoost's strong performance

---

## Individual Contributions

### Edmond Niu

- **Data Collection & Integration**: Implemented multi-source API integration (NOAA, IEM ASOS, OpenMeteo) with robust error handling and data validation
- **Feature Engineering**: Designed and implemented 50+ derived features including cyclical time embeddings, polynomial features, rolling windows, and lagged features
- **Enhanced XGBoost Model**: Implemented complete XGBoost pipeline with hyperparameter tuning, feature selection, and preprocessing (null handling, outlier detection, imputation strategies)
- **Backend Fast API Server**: Created a Fast API server with backend endpoints to expose core web application functionality to display to the user in the frontend
- **Frontend Development**: Built monitoring dashboard for real-time visualization of predictions, signals, positions, and portfolio performance

### Nicholas Nease

- **Temporal Transformer**: Designed and implemented custom 430-line PyTorch transformer architecture with positional encoding, multi-head self-attention, and sequence processing for time-series forecasting
- **Hyperparameter Optimization**: Implemented Optuna integration with TPE Bayesian sampler, median pruning, and early stopping for efficient transformer tuning (50 trials)
- **Ensemble Model**: Implemented weighted ensemble with scipy optimization for weight learning, law of total variance for uncertainty quantification, and calibrated probability distributions
- **Agentic Trading System**: Built complete autonomous betting bot (967 lines) with integer PMF computation, expected value calculation, Kelly criterion sizing, real-time temperature monitoring, and autonomous position management
- **Production Infrastructure**: Implemented error handling, multi-level logging, real-time monitoring (portfolio MTM, position health), state persistence, and rate limiting for 24/7 production operation
- **Simulation & Evaluation**: Designed backtesting framework, implemented ablation studies, and conducted comprehensive model comparison and error analysis
