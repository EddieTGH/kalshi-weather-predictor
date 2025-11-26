# Heroku Deployment Guide for Weather Observation Polling

## Overview

This guide explains how to deploy `poll_weather_api.py` to Heroku to run continuously in the cloud.

## Prerequisites

1. **Heroku Account**: Sign up at [heroku.com](https://www.heroku.com)
2. **Heroku CLI**: Install from [devcenter.heroku.com/articles/heroku-cli](https://devcenter.heroku.com/articles/heroku-cli)
3. **Git**: Ensure git is installed

## Files Created for Heroku

✅ **`Procfile`** - Tells Heroku to run `poll_weather_api.py` as a worker process
✅ **`runtime.txt`** - Specifies Python 3.13.7
✅ **`requirements.txt`** - Already exists with dependencies

## ⚠️ IMPORTANT: Heroku Filesystem Warning

**Heroku has an ephemeral filesystem** - any files written (like `observation_times.txt`) will be **LOST** when the dyno restarts (which happens at least once every 24 hours).

### Solutions:

1. **Use AWS S3** (Recommended) - Store logs in cloud storage
2. **Use Heroku Postgres** - Store observations in a database
3. **Accept Data Loss** - For testing only

See "Persistent Storage Setup" section below for S3 integration.

---

## Quick Deployment Steps

### 1. Login to Heroku

```bash
heroku login
```

### 2. Create a New Heroku App

```bash
cd /Users/edmondniu/Documents/kalshi_weather
heroku create kalshi-weather-poller
```

(Replace `kalshi-weather-poller` with your desired app name)

### 3. Initialize Git (if not already done)

```bash
git init
git add .
git commit -m "Initial commit for Heroku deployment"
```

### 4. Deploy to Heroku

```bash
git push heroku main
```

(Use `master` instead of `main` if that's your default branch)

### 5. Scale the Worker Dyno

Since this is a background worker (not a web server), you need to scale it:

```bash
heroku ps:scale worker=1
```

### 6. View Logs

```bash
heroku logs --tail
```

---

## Persistent Storage Setup (AWS S3)

### Option 1: Install boto3 for S3

1. Add to `requirements.txt`:

```
boto3>=1.28.0
```

2. Set Heroku config vars:

```bash
heroku config:set AWS_ACCESS_KEY_ID=your_key
heroku config:set AWS_SECRET_ACCESS_KEY=your_secret
heroku config:set S3_BUCKET_NAME=your-bucket-name
```

3. Use the enhanced `poll_weather_api_s3.py` script (see below)

### Option 2: Use Heroku Postgres

1. Add Postgres addon:

```bash
heroku addons:create heroku-postgresql:essential-0
```

2. Add `psycopg2` to requirements.txt:

```
psycopg2-binary>=2.9.0
```

3. Modify script to write to database instead of file

---

## Environment Variables

Set any environment variables your script needs:

```bash
heroku config:set STARTING_TIME_UTC="2025-11-26T15:35:00"
heroku config:set STATION="KDEN"
```

To view all config vars:

```bash
heroku config
```

---

## Monitoring & Management

### View Running Processes

```bash
heroku ps
```

### Restart the Worker

```bash
heroku restart
```

### Stop the Worker

```bash
heroku ps:scale worker=0
```

### Start the Worker

```bash
heroku ps:scale worker=1
```

### View Real-Time Logs

```bash
heroku logs --tail --source app
```

---

## Cost Considerations

- **Eco Dyno**: $5/month (sleeps after 30 mins of inactivity - NOT suitable for 24/7 polling)
- **Basic Dyno**: $7/month (runs 24/7 - REQUIRED for continuous polling)
- **Standard Dyno**: $25+/month (more performance)

**Recommendation**: Use Basic dyno for continuous operation

```bash
heroku ps:type basic
```

---

## Troubleshooting

### Worker Not Running

Check if worker is scaled:

```bash
heroku ps
```

Should show:

```
=== worker (Basic): python poll_weather_api.py (1)
worker.1: up 2025/11/26 10:30:00 -0700 (~ 1h ago)
```

### Import Errors

Make sure all dependencies are in `requirements.txt`:

```bash
pip freeze > requirements.txt
git add requirements.txt
git commit -m "Update requirements"
git push heroku main
```

### Logs Show Errors

View detailed logs:

```bash
heroku logs --tail
```

### Dyno Keeps Restarting

Check memory usage - if exceeding limits, upgrade dyno type:

```bash
heroku ps:type standard-1x
```

---

## Updating Your Code

When you make changes to `poll_weather_api.py`:

```bash
git add poll_weather_api.py
git commit -m "Updated polling logic"
git push heroku main
heroku restart
```

---

## Alternative: Run Locally but Keep Alive

If you prefer to run locally but want it to keep running:

```bash
# Use tmux or screen
tmux new -s weather_poller
python poll_weather_api.py
# Ctrl+B, then D to detach
```

---

## Next Steps

1. ✅ Deploy to Heroku
2. ⚠️ Set up S3 or Postgres for persistent storage
3. ✅ Monitor logs for first 24 hours
4. ✅ Set up alerting if worker crashes

---

## Support

For Heroku issues: [devcenter.heroku.com](https://devcenter.heroku.com)
For script issues: Check logs with `heroku logs --tail`
