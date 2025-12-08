# Attribution

This document provides detailed attribution for all external sources, tools, frameworks, and AI assistance used in this project.

---

## AI-Generated Code

**Claude AI (Anthropic)** was used extensively throughout all stages of this project for coding support, including:

- Code generation and implementation assistance
- Debugging and error resolution
- Architecture design discussions
- Documentation and code comments
- Optimization suggestions
- Best practices guidance

**Specific areas where Claude AI assisted:**
- Temporal transformer architecture implementation
- Optuna hyperparameter optimization setup
- Ensemble model weight optimization
- Integer PMF computation for betting strategy
- Production-grade error handling and logging
- Asynchronous programming patterns
- Data preprocessing and feature engineering logic
- Model evaluation and metrics calculation

**Important Note**: All AI-generated code was reviewed, tested, modified, and integrated by the project authors (Edmond Niu and Nicholas Nease). The authors take full responsibility for the final implementation and any errors therein.

---

## Kalshi Trading Bot Framework

**Author**: Michael Scutari (Duke University student)

**Attribution**: The core trading bot framework located in `kalshi_trading/kalshi-bot/` was authored by Michael Scutari and used with permission in this project.

**Files authored by Michael Scutari:**
- All files in `kalshi_trading/kalshi-bot/` **EXCEPT**:
  - `src/strategies/simple_weather_strategy.py` (authored by Nicholas Nease)
  - `src/strategies/weather_strategy.py` (if present, authored by Nicholas Nease)
  - Any other files with "weather" in the filename

**Scutari's framework provides:**
- Base strategy interface (`src/strategies/base.py`)
- Kalshi API client wrapper
- Order execution and risk management utilities
- Portfolio tracking infrastructure
- Frontend logging utilities
- Main bot orchestration (`src/main.py`)

**Our contributions built on this framework:**
- Weather prediction integration
- Integer PMF-based market evaluation
- Kelly criterion position sizing
- Autonomous temperature monitoring and exits
- Production-grade error handling and state persistence

**License**: [Specify Michael Scutari's license if known, or mark as "Used with permission"]

---

## Data Sources

### NOAA National Centers for Environmental Information (NCEI)
- **Source**: National Oceanic and Atmospheric Administration
- **Website**: https://www.ncdc.noaa.gov/cdo-web/
- **API**: Climate Data Online (CDO) Web Services v2
- **Data Used**: Historical daily weather observations for Denver, CO (KDEN)
  - Maximum temperature (TMAX)
  - Minimum temperature (TMIN)
  - Average temperature (TAVG)
  - Precipitation (PRCP)
  - Snowfall (SNOW)
  - Average wind speed (AWND)
- **Date Range**: 30+ years of historical data
- **License**: U.S. Government public domain data
- **Citation**: NOAA National Centers for Environmental Information. Climate Data Online. Accessed December 2024. https://www.ncdc.noaa.gov/cdo-web/

### Iowa Environmental Mesonet (IEM) ASOS Network
- **Source**: Iowa State University Department of Agronomy
- **Website**: https://mesonet.agron.iastate.edu/
- **API**: IEM ASOS (Automated Surface Observing System) data access
- **Data Used**: High-frequency (5-minute) weather observations for KDEN
  - Temperature (tmpf)
  - Dew point (dwpf)
  - Wind speed (sknt)
  - Relative humidity (relh)
  - Hourly precipitation (p01i)
- **Date Range**: 3+ years of hourly/sub-hourly observations
- **License**: Data freely available for research and educational purposes
- **Citation**: Iowa Environmental Mesonet, Iowa State University. ASOS Network Data. Accessed December 2024. https://mesonet.agron.iastate.edu/

### OpenMeteo Weather API
- **Source**: Open-Meteo.com
- **Website**: https://open-meteo.com/
- **API**: Historical Weather API (multi-model ensemble)
- **Data Used**: Daily weather forecasts from multiple models
  - GFS Seamless (NOAA Global Forecast System)
  - ICON Seamless (German Weather Service)
  - GEM Seamless (Canadian Meteorological Centre)
- **Date Range**: 3+ years of historical forecast data
- **License**: Attribution 4.0 International (CC BY 4.0)
- **Citation**: Open-Meteo.com. Historical Weather API. Accessed December 2024. https://open-meteo.com/

### Kalshi Markets
- **Source**: Kalshi, Inc.
- **Website**: https://kalshi.com/
- **API**: Kalshi Exchange API
- **Data Used**:
  - Weather prediction market prices (KXHIGHDEN series)
  - Market metadata (tickers, subtitles, settlement rules)
  - Historical bid/ask spreads
- **Purpose**: Real-time market data for trading strategy evaluation
- **License**: Data accessed via Kalshi API subject to Kalshi Terms of Service
- **Citation**: Kalshi, Inc. Kalshi Exchange API. Accessed December 2024. https://kalshi.com/

---

## Open Source Libraries and Frameworks

### Machine Learning & Deep Learning
- **PyTorch** (v2.0+)
  - License: BSD-3-Clause
  - Website: https://pytorch.org/
  - Used for: Temporal transformer implementation, GPU acceleration

- **XGBoost** (v1.7+)
  - License: Apache License 2.0
  - Website: https://xgboost.ai/
  - Used for: Gradient boosting baseline model

- **scikit-learn** (v1.3+)
  - License: BSD-3-Clause
  - Website: https://scikit-learn.org/
  - Used for: Model evaluation metrics, preprocessing utilities

- **Optuna** (v3.0+)
  - License: MIT
  - Website: https://optuna.org/
  - Used for: Bayesian hyperparameter optimization

### Numerical & Scientific Computing
- **NumPy** (v1.24+)
  - License: BSD-3-Clause
  - Website: https://numpy.org/
  - Used for: Array operations, mathematical computations

- **SciPy** (v1.11+)
  - License: BSD-3-Clause
  - Website: https://scipy.org/
  - Used for: Optimization (ensemble weights), statistical functions (normal CDF for PMF)

- **Pandas** (v2.0+)
  - License: BSD-3-Clause
  - Website: https://pandas.pydata.org/
  - Used for: Data manipulation, time series processing

### Asynchronous Programming
- **asyncio** (Python standard library)
  - License: Python Software Foundation License
  - Used for: Concurrent bot operations (prediction, monitoring, portfolio tracking)

---

## Research & Methodology Inspiration

### Transformer Architecture
- **Paper**: "Attention Is All You Need" (Vaswani et al., 2017)
- **Citation**: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In Advances in neural information processing systems (pp. 5998-6008).
- **Implementation**: Custom PyTorch implementation based on architecture principles from the paper

### Ensemble Methods
- **Concept**: Weighted ensemble combining predictions from multiple models
- **Optimization**: SciPy's SLSQP (Sequential Least Squares Programming)
- **Uncertainty Quantification**: Law of total variance for combining model uncertainties

### Kelly Criterion
- **Original Paper**: "A New Interpretation of Information Rate" (Kelly, 1956)
- **Citation**: Kelly, J. L. (1956). A new interpretation of information rate. Bell System Technical Journal, 35(4), 917-926.
- **Implementation**: Fractional Kelly criterion for position sizing in betting strategy

### Integer Probability Mass Functions
- **Concept**: Discretizing continuous distributions for prediction markets
- **Method**: Normal CDF integration over integer bins [k-0.5, k+0.5)
- **Implementation**: Custom implementation using scipy.stats.norm.cdf

---

## Code Structure & Design Patterns

### Modular Architecture
- **Pattern**: Object-oriented design with abstract base classes
- **Inspiration**: scikit-learn's fit/predict interface
- **Files**: `ensemble/ensemble_model.py`, `models/base_model.py`

### Production Design Patterns
- **Error Handling**: Try/except with logging and graceful degradation
- **State Persistence**: JSON serialization for crash recovery
- **Async Patterns**: Event loop with concurrent tasks
- **Monitoring**: Mark-to-market portfolio tracking

---

## Documentation & Development Tools

### Jupyter Notebooks
- **License**: BSD-3-Clause
- **Used for**: Rubric documentation and technical explanations

### Markdown
- **Used for**: README, ATTRIBUTION, and documentation files

### Git & GitHub
- **Used for**: Version control and collaboration

---

## Acknowledgments

### Academic
- **Duke University**: Educational institution where this project was developed
- **Course Instructors**: For guidance on machine learning concepts and project requirements

### Community Resources
- **Stack Overflow**: Problem-solving and debugging assistance
- **PyTorch Documentation**: API references and tutorials
- **Optuna Documentation**: Hyperparameter tuning best practices

---

## Third-Party Code Snippets

While most code was written by the authors (with AI assistance), the following common patterns may have been adapted from documentation examples:

1. **PyTorch Transformer Examples**: Positional encoding implementation adapted from PyTorch documentation
2. **Optuna Examples**: TPE sampler configuration adapted from Optuna tutorials
3. **Async Patterns**: Event loop patterns adapted from Python asyncio documentation

All such adaptations are standard programming patterns and fall under fair use for educational purposes.

---

## Disclaimer

This project is for **educational and research purposes only**. The trading strategies implemented here are experimental and have not been tested for production trading with real capital at scale.

- The authors make no guarantees about the profitability or safety of the trading strategies
- Past performance (including the $43.12 profit example) does not guarantee future results
- Users should conduct their own due diligence before deploying any trading systems

---

## Contact

For questions about attributions or to report missing credits:
- **Edmond Niu**: [Contact information]
- **Nicholas Nease**: [Contact information]

---

**Last Updated**: December 8, 2024

---

## License Compliance Summary

This project uses the following licenses:
- ✅ **BSD-3-Clause**: PyTorch, NumPy, SciPy, scikit-learn, Pandas
- ✅ **MIT**: Optuna
- ✅ **Apache 2.0**: XGBoost
- ✅ **CC BY 4.0**: OpenMeteo data
- ✅ **Public Domain**: NOAA data
- ✅ **Academic Use**: IEM ASOS data
- ✅ **Permission-based**: Michael Scutari's kalshi-bot framework
- ✅ **AI-assisted**: Claude AI (all generated code reviewed and owned by authors)

All licenses are compatible with educational use and open-source distribution.
