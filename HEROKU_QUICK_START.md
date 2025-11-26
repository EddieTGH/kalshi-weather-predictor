# Heroku Quick Start - Weather Poller

## Deploy in 5 Steps

```bash
# 1. Login to Heroku
heroku login

# 2. Create app
heroku create kalshi-weather-poller

# 3. Deploy
git add .
git commit -m "Ready for Heroku"
git push heroku main

# 4. Start the worker
heroku ps:scale worker=1

# 5. Check logs
heroku logs --tail
```

## Optional: Add S3 Storage (Persistent Logs)

```bash
# Add boto3 to requirements
echo "boto3>=1.28.0" >> requirements.txt

# Set environment variables
heroku config:set USE_S3=true
heroku config:set S3_BUCKET_NAME=your-bucket-name
heroku config:set AWS_ACCESS_KEY_ID=your_key  
heroku config:set AWS_SECRET_ACCESS_KEY=your_secret

# Redeploy
git add requirements.txt
git commit -m "Add S3 support"
git push heroku main
heroku restart
```

## Manage Your App

```bash
# View status
heroku ps

# Stop worker
heroku ps:scale worker=0

# Start worker
heroku ps:scale worker=1

# View logs
heroku logs --tail

# Set custom start time
heroku config:set STARTING_TIME_UTC="2025-11-26T18:00:00"
```

## Cost

- **Basic Dyno**: $7/month (required for 24/7 operation)
- Upgrade: `heroku ps:type basic`

## Full Documentation

See `HEROKU_DEPLOYMENT.md` for complete guide.
