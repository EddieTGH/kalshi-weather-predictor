# Heroku Deployment Guide

This guide walks you through deploying the dashboard backend to Heroku.

## Prerequisites

1. [Heroku CLI](https://devcenter.heroku.com/articles/heroku-cli) installed
2. Heroku account created
3. Git repository initialized

## Step 1: Create Heroku App

```bash
# Login to Heroku
heroku login

# Create a new Heroku app
heroku create your-app-name

# Or let Heroku generate a name
heroku create
```

## Step 2: Add PostgreSQL Database

```bash
# Add Heroku Postgres addon (free tier)
heroku addons:create heroku-postgresql:essential-0

# Verify it was added
heroku addons
```

The `DATABASE_URL` environment variable will be automatically set.

## Step 3: Set Environment Variables

```bash
# Set JWT secret (generate a secure random string)
heroku config:set JWT_SECRET="$(openssl rand -hex 32)"

# Set JWT algorithm
heroku config:set JWT_ALGORITHM=HS256

# Set JWT expiration hours
heroku config:set JWT_EXPIRATION_HOURS=24

# Set CORS origins (update with your Vercel frontend URL)
heroku config:set CORS_ORIGINS="https://your-frontend.vercel.app,http://localhost:3000"

# Set Bcrypt salt rounds
heroku config:set BCRYPT_SALT_ROUNDS=12

# View all config vars
heroku config
```

## Step 4: File Access Configuration

Since the bot data files are in `../frontend_data/` relative to the backend, you need to ensure these files are accessible on Heroku.

**Option A: Copy files to backend directory**

Before deploying, copy the data files into the backend directory:

```bash
cd kalshi_trading/kalshi-bot/dashboard_backend

# Create data directories
mkdir -p frontend_data data logs

# Copy files
cp ../frontend_data/*.jsonl ./frontend_data/
cp ../frontend_data/*.json ./frontend_data/
cp ../data/*.jsonl ./data/
cp ../logs/bot.log ./logs/
```

Then update `config.py` to use local paths instead of parent directories.

**Option B: Deploy entire kalshi-bot directory**

Deploy the entire `kalshi-bot` directory to Heroku, not just `dashboard_backend`.

Update your `Procfile` to:
```
web: cd dashboard_backend && uvicorn main:app --host 0.0.0.0 --port $PORT
```

## Step 5: Deploy to Heroku

```bash
# Navigate to dashboard_backend directory
cd kalshi_trading/kalshi-bot/dashboard_backend

# Initialize git if not already done
git init

# Add Heroku remote (if not already added)
heroku git:remote -a your-app-name

# Add files
git add .

# Commit
git commit -m "Initial backend deployment"

# Push to Heroku
git push heroku main
```

If your branch is named `master` instead of `main`:
```bash
git push heroku master
```

## Step 6: Initialize Database Schema

```bash
# Run a one-off dyno to initialize the database
heroku run python -c "from database import db; db.initialize_schema()"

# Or SSH into the dyno
heroku run bash
>>> python -c "from database import db; db.initialize_schema()"
>>> exit
```

## Step 7: Create Initial User

```bash
# Run the create_test_user script
heroku run python create_test_user.py

# Or create a custom user
heroku run python -c "
from database import db
from models import UserCreate
import bcrypt

def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
    return hashed.decode('utf-8')

db.initialize_schema()
user_data = UserCreate(
    username='your_username',
    password_hash=hash_password('your_password'),
    kalshi_api_key='your-kalshi-api-key',
    kalshi_private_key_path='/path/to/private_key.pem'
)
user = db.create_user(user_data)
print(f'User created: {user.username}')
"
```

## Step 8: Verify Deployment

```bash
# Open the app in browser
heroku open

# View logs
heroku logs --tail

# Check app status
heroku ps

# Test health endpoint
curl https://your-app-name.herokuapp.com/health
```

## Step 9: Update Frontend API URL

In your frontend `.env.local` (or Vercel environment variables):

```env
NEXT_PUBLIC_API_URL=https://your-app-name.herokuapp.com
```

## Troubleshooting

### View Logs

```bash
# Real-time logs
heroku logs --tail

# Recent logs
heroku logs --num 200

# Filter by source
heroku logs --source app
```

### Restart App

```bash
heroku restart
```

### Scale Dynos

```bash
# Check current dyno status
heroku ps

# Scale web dynos (free tier allows 1)
heroku ps:scale web=1
```

### Database Access

```bash
# Connect to PostgreSQL
heroku pg:psql

# View database info
heroku pg:info
```

### Config Variables

```bash
# List all config vars
heroku config

# Set a config var
heroku config:set KEY=value

# Unset a config var
heroku config:unset KEY
```

### Python Version Issues

If you encounter Python version errors, update `runtime.txt`:

```
python-3.11.6
```

Or check available versions:
```bash
heroku buildpacks:info heroku/python
```

## Continuous Deployment

### Option 1: GitHub Integration

1. Go to Heroku Dashboard → Your App → Deploy tab
2. Connect to GitHub repository
3. Enable "Automatic Deploys" from main branch
4. Every push to main will trigger a deployment

### Option 2: Heroku Git

Continue using `git push heroku main` for manual deployments.

## Production Checklist

- [ ] Set strong `JWT_SECRET` (not the default)
- [ ] Configure CORS to allow only your frontend domain
- [ ] Set up Heroku Postgres backups
- [ ] Enable Heroku SSL (automatic for all apps)
- [ ] Set up monitoring (Heroku Dashboard or external)
- [ ] Review and test all API endpoints
- [ ] Create production users with real Kalshi credentials
- [ ] Set up log drains for long-term log storage (optional)
- [ ] Configure environment-specific settings

## Cost Considerations

### Free Tier Limitations

- Dyno sleeps after 30 minutes of inactivity
- 550-1000 free dyno hours per month
- Heroku Postgres free tier: 10,000 rows

### Upgrading

To keep the app always running and get more database capacity:

```bash
# Upgrade dyno to Hobby ($7/month)
heroku ps:resize web=hobby

# Upgrade Postgres to Hobby Basic ($9/month, 10M rows)
heroku addons:create heroku-postgresql:hobby-basic
```

## Security Best Practices

1. **Never commit `.env` file** - Use Heroku config vars
2. **Use strong JWT secrets** - Generate with `openssl rand -hex 32`
3. **Enable HTTPS only** - Heroku provides this by default
4. **Limit CORS origins** - Only allow your frontend domain
5. **Rotate secrets regularly** - Update JWT_SECRET periodically
6. **Monitor logs** - Watch for suspicious activity
7. **Use Kalshi demo API** - Test with demo before production

## Additional Resources

- [Heroku Python Support](https://devcenter.heroku.com/articles/python-support)
- [Heroku Postgres](https://devcenter.heroku.com/articles/heroku-postgresql)
- [Heroku Logs](https://devcenter.heroku.com/articles/logging)
- [Heroku CLI Commands](https://devcenter.heroku.com/articles/heroku-cli-commands)
