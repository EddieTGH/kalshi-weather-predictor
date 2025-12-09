# Vercel Deployment Guide

This guide walks you through deploying the Weather Trading Dashboard frontend to Vercel.

## Prerequisites

1. GitHub account with your code pushed to a repository
2. Vercel account (free tier works great)
3. Backend API deployed to Heroku (see `../kalshi-bot/dashboard_backend/HEROKU_DEPLOY.md`)

## Option 1: GitHub Integration (Recommended)

### Step 1: Push to GitHub

```bash
cd /Users/username/Documents/kalshi_weather/frontend_dashboard

# Initialize git if not already done
git init

# Add files
git add .

# Commit
git commit -m "Initial frontend commit"

# Add remote (create repo on GitHub first)
git remote add origin https://github.com/YOUR_USERNAME/weather-trading-dashboard.git

# Push
git push -u origin main
```

### Step 2: Import to Vercel

1. Go to [Vercel Dashboard](https://vercel.com/dashboard)
2. Click "Add New..." → "Project"
3. Import your GitHub repository
4. Configure project settings:
   - **Framework Preset**: Next.js
   - **Root Directory**: `frontend_dashboard` (if monorepo)
   - **Build Command**: `npm run build` (auto-detected)
   - **Output Directory**: `.next` (auto-detected)
   - **Install Command**: `npm install` (auto-detected)

### Step 3: Configure Environment Variables

In the Vercel project settings, add:

```
NEXT_PUBLIC_API_URL=https://your-backend-app.herokuapp.com
```

**Important**: Replace `your-backend-app` with your actual Heroku app name.

### Step 4: Deploy

1. Click "Deploy"
2. Wait for build to complete (~2-3 minutes)
3. Visit your deployment URL: `https://your-app.vercel.app`

### Step 5: Enable Automatic Deployments

Vercel automatically deploys:

- **Production**: Every push to `main` branch
- **Preview**: Every push to other branches and pull requests

## Option 2: Vercel CLI

### Step 1: Install Vercel CLI

```bash
npm install -g vercel
```

### Step 2: Login

```bash
vercel login
```

### Step 3: Deploy

```bash
cd /Users/username/Documents/kalshi_weather/frontend_dashboard

# Deploy to preview
vercel

# Deploy to production
vercel --prod
```

### Step 4: Set Environment Variables

```bash
# Set environment variable
vercel env add NEXT_PUBLIC_API_URL

# Enter value when prompted:
# https://your-backend-app.herokuapp.com

# Choose environments:
# Production: Yes
# Preview: Yes
# Development: No (use .env.local for local dev)
```

## Post-Deployment Configuration

### Update Backend CORS

After deploying, update your backend's CORS settings to allow requests from Vercel:

1. On Heroku, set the `CORS_ORIGINS` environment variable:

```bash
heroku config:set CORS_ORIGINS="https://your-frontend-app.vercel.app,http://localhost:3000"
```

Or in your backend `.env`:

```
CORS_ORIGINS=https://your-frontend-app.vercel.app,http://localhost:3000
```

2. Restart your Heroku backend:

```bash
heroku restart
```

### Custom Domain (Optional)

1. Go to Vercel Dashboard → Your Project → Settings → Domains
2. Add your custom domain (e.g., `dashboard.yourdomain.com`)
3. Follow DNS configuration instructions
4. Update CORS settings in backend to include custom domain

## Vercel Project Settings

### Build & Development Settings

- **Framework**: Next.js
- **Node.js Version**: 18.x (auto-detected from package.json)
- **Build Command**: `npm run build`
- **Output Directory**: `.next`
- **Install Command**: `npm install`
- **Development Command**: `npm run dev`

### Environment Variables

| Variable              | Value                                | Description     |
| --------------------- | ------------------------------------ | --------------- |
| `NEXT_PUBLIC_API_URL` | `https://your-backend.herokuapp.com` | Backend API URL |

**Note**: All `NEXT_PUBLIC_*` variables are exposed to the browser.

## Deployment Workflow

```
Local Development
    ↓
git push to GitHub
    ↓
Vercel detects push
    ↓
Vercel builds Next.js app
    ↓
Vercel deploys to global edge network
    ↓
Dashboard available at: your-app.vercel.app
```

## Testing Deployment

After deployment, test all features:

1. **Login Flow**

   ```bash
   # Test login endpoint
   curl https://your-frontend.vercel.app/login
   ```

2. **Dashboard Access**

   - Navigate to `https://your-frontend.vercel.app`
   - Should redirect to `/login` if not authenticated
   - Login with your credentials
   - Should see dashboard with all components

3. **API Connectivity**
   - Check browser console for errors
   - Verify data loads in all cards/tables
   - Check Network tab for API calls

## Troubleshooting

### Build Failures

**Error**: `Module not found`

```bash
# Solution: Ensure all imports use correct paths
# Check that all files exist and are properly named
```

**Error**: `Type errors in production build`

```bash
# Solution: Fix TypeScript errors locally first
npm run build  # Test build locally
```

### Runtime Errors

**Error**: `Failed to load observations`

- Check `NEXT_PUBLIC_API_URL` is set correctly
- Verify backend is running and accessible
- Check CORS settings on backend

**Error**: `401 Unauthorized`

- Clear browser localStorage and login again
- Check JWT token expiration settings
- Verify user credentials in backend

### CORS Issues

If you see CORS errors in browser console:

1. Check backend `CORS_ORIGINS` includes your Vercel URL
2. Ensure backend is using correct middleware configuration
3. Verify Vercel URL is correct (check for `www.` vs no `www.`)

### Environment Variables Not Working

1. Ensure variable name starts with `NEXT_PUBLIC_`
2. Rebuild and redeploy after adding environment variables
3. Check Vercel Dashboard → Settings → Environment Variables

## Monitoring

### Vercel Analytics

1. Go to Vercel Dashboard → Your Project → Analytics
2. View page load times, traffic, and errors
3. Free tier includes basic analytics

### Custom Logging

Add console logs for debugging:

```typescript
console.log("API URL:", process.env.NEXT_PUBLIC_API_URL);
console.log("Fetching data from:", endpoint);
```

View logs in Vercel Dashboard → Deployments → Your Deployment → Runtime Logs

## Performance Optimization

### Vercel Edge Network

- Automatic CDN distribution
- Global edge locations
- HTTPS by default
- HTTP/2 and HTTP/3 support

### Build Optimization

```json
// next.config.ts
export default {
  reactStrictMode: true,
  swcMinify: true, // Faster minification
  compress: true,  // Gzip compression
}
```

### Image Optimization

If you add images, use Next.js Image component:

```typescript
import Image from "next/image";

<Image src="/logo.png" width={200} height={100} alt="Logo" />;
```

## Security Best Practices

1. **Environment Variables**: Never commit `.env.local` to git
2. **API Keys**: Only expose `NEXT_PUBLIC_*` variables (backend URL is safe)
3. **HTTPS**: Vercel provides automatic HTTPS
4. **CORS**: Keep CORS origins restrictive (only your domains)
5. **Authentication**: JWT tokens expire after 24 hours

## Cost Considerations

### Free Tier Limits

- **Builds**: Unlimited
- **Bandwidth**: 100 GB/month
- **Serverless Function Executions**: 100 GB-hours
- **Edge Middleware**: 1,000,000 edge requests

**Note**: Weather trading dashboard should easily fit within free tier limits.

### Upgrading

If you need more resources:

```
Pro Plan: $20/month
- Higher limits
- Advanced analytics
- Team features
```

## Continuous Deployment

### Automatic Deployments

Every push to `main` triggers:

1. Build on Vercel
2. Preview deployment
3. Automatic promotion to production (if successful)

### Preview Deployments

Every pull request gets:

- Unique preview URL
- Full production build
- Separate environment

### Rollback

If deployment fails:

1. Go to Vercel Dashboard → Deployments
2. Find previous successful deployment
3. Click "Promote to Production"

## Additional Resources

- [Vercel Docs](https://vercel.com/docs)
- [Next.js Deployment](https://nextjs.org/docs/deployment)
- [Vercel CLI Reference](https://vercel.com/docs/cli)
- [Environment Variables](https://vercel.com/docs/concepts/projects/environment-variables)

## Support

For issues:

1. Check Vercel Dashboard → Deployments → Runtime Logs
2. Check browser console for client-side errors
3. Verify backend is responding (test with curl)
4. Check CORS configuration

## Success Checklist

- [ ] Frontend deployed to Vercel
- [ ] Environment variable `NEXT_PUBLIC_API_URL` set
- [ ] Backend CORS updated with Vercel URL
- [ ] Login flow works
- [ ] All dashboard components load data
- [ ] Auto-refresh works (check after 15-60 seconds)
- [ ] Logout redirects to login
- [ ] Mobile responsive (test on phone)
