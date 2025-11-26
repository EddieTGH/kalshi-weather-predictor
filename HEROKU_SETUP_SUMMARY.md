# Heroku Setup - Files Created & Modified

## ✅ Files Created for Heroku Deployment

### 1. **Procfile** 
Tells Heroku to run `poll_weather_api.py` as a background worker process.

```
worker: python poll_weather_api.py
```

### 2. **runtime.txt**
Specifies Python version for Heroku.

```
python-3.13.7
```

### 3. **storage_handler.py** (NEW MODULE)
Handles persistent storage - supports both local files and AWS S3.

**Features:**
- Auto-detects environment (local vs S3)
- Graceful fallback if S3 fails
- Configurable via environment variables

**Usage:**
```python
from storage_handler import get_storage_handler
storage = get_storage_handler()
storage.append("log entry")
```

### 4. **HEROKU_DEPLOYMENT.md**
Comprehensive deployment guide with:
- Prerequisites
- Step-by-step deployment
- S3 setup instructions
- Postgres setup instructions
- Troubleshooting guide
- Cost breakdown

### 5. **HEROKU_QUICK_START.md**
Quick reference for common operations.

---

## ✅ Files Modified for Heroku

### 1. **poll_weather_api.py**

**Changes Made:**
- ✅ Added environment variable support for configuration
- ✅ Integrated `storage_handler` for S3/local file switching
- ✅ Backward compatible - still works locally without changes
- ✅ Config via env vars: `STATION`, `STARTING_TIME_UTC`, `USE_S3`, `S3_BUCKET_NAME`

**New Environment Variables:**
```bash
STATION=KDEN                          # Weather station
STARTING_TIME_UTC=2025-11-26T15:35:00 # Start time
USE_S3=true                           # Enable S3 storage  
S3_BUCKET_NAME=your-bucket            # S3 bucket name
AWS_ACCESS_KEY_ID=xxx                 # AWS credentials
AWS_SECRET_ACCESS_KEY=xxx             # AWS credentials
```

---

## 📁 Project Structure (Heroku-Ready)

```
kalshi_weather/
├── Procfile                    # NEW - Heroku process file
├── runtime.txt                 # NEW - Python version
├── requirements.txt            # Existing (no changes needed)
├── storage_handler.py          # NEW - S3/file storage module
├── forecast_fetcher.py         # Existing (no changes)
├── poll_weather_api.py         # MODIFIED - env vars + storage
├── HEROKU_DEPLOYMENT.md        # NEW - Full deployment guide
├── HEROKU_QUICK_START.md       # NEW - Quick reference
└── HEROKU_SETUP_SUMMARY.md     # NEW - This file
```

---

## 🚀 Deployment Options

### Option 1: Local File Storage (Testing Only)

⚠️ **WARNING:** Files will be lost on dyno restart (every 24hrs)

```bash
git add .
git commit -m "Deploy to Heroku"
git push heroku main
heroku ps:scale worker=1
```

### Option 2: AWS S3 Storage (Recommended for Production)

✅ **Persistent storage** - survives dyno restarts

**Steps:**
1. Create S3 bucket
2. Get AWS credentials
3. Set Heroku config vars:
   ```bash
   heroku config:set USE_S3=true
   heroku config:set S3_BUCKET_NAME=your-bucket
   heroku config:set AWS_ACCESS_KEY_ID=xxx
   heroku config:set AWS_SECRET_ACCESS_KEY=xxx
   ```
4. Add boto3 to requirements.txt:
   ```bash
   echo "boto3>=1.28.0" >> requirements.txt
   ```
5. Deploy:
   ```bash
   git add requirements.txt
   git commit -m "Add S3 support"
   git push heroku main
   ```

### Option 3: Heroku Postgres (Alternative)

Store observations in PostgreSQL database instead of files.

**Steps:**
1. Add Postgres addon:
   ```bash
   heroku addons:create heroku-postgresql:essential-0
   ```
2. Modify `poll_weather_api.py` to write to database
3. Add `psycopg2-binary>=2.9.0` to requirements.txt

---

## 🔧 How It Works

### Local Development (No Changes Required)
Script runs exactly as before - writes to `observation_times.txt`

### Heroku Deployment with S3
1. Script detects `USE_S3=true` environment variable
2. Loads `storage_handler` module
3. Writes to S3 instead of local file
4. If S3 fails, falls back to local file

### Backward Compatibility
✅ Old local usage still works without any changes
✅ No breaking changes to existing functionality
✅ S3 is optional - local file is default

---

## 📊 Testing the Deployment

### Before Deploying

Test locally with S3:
```bash
export USE_S3=true
export S3_BUCKET_NAME=test-bucket
export AWS_ACCESS_KEY_ID=xxx
export AWS_SECRET_ACCESS_KEY=xxx
python poll_weather_api.py
```

### After Deploying

Monitor logs:
```bash
heroku logs --tail
```

Look for:
```
✓ S3 storage initialized: s3://your-bucket/observation_times.txt
✓ Fetched forecast data: 48 hourly periods
Now polling for: 08:35 MST observation
```

---

## 💰 Cost Breakdown

| Item | Cost | Notes |
|------|------|-------|
| Heroku Basic Dyno | $7/month | Required for 24/7 operation |
| AWS S3 | ~$0.50/month | Minimal (few MB of text) |
| **Total** | **~$7.50/month** | |

**Eco Dyno ($5/month) NOT suitable** - sleeps after 30 mins

---

## ✅ Next Steps

1. **Deploy to Heroku** (see HEROKU_QUICK_START.md)
2. **Set up S3** (recommended) or accept ephemeral storage
3. **Monitor for 24 hours** to ensure stability
4. **Set alerts** if worker crashes (Heroku dashboard)

---

## 📚 Documentation Files

- `HEROKU_QUICK_START.md` - 5-minute deployment guide
- `HEROKU_DEPLOYMENT.md` - Complete reference
- `README_FORECAST_INTEGRATION.md` - Forecast system docs
- `HEROKU_SETUP_SUMMARY.md` - This file

---

## 🆘 Support

**Heroku Issues:** [devcenter.heroku.com](https://devcenter.heroku.com)  
**S3 Issues:** [docs.aws.amazon.com/s3](https://docs.aws.amazon.com/s3/)  
**Script Issues:** Check `heroku logs --tail`
