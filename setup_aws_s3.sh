#!/bin/bash
# Complete AWS S3 + IAM Setup Script for Heroku
# Run this script to set up everything automatically

set -e  # Exit on any error

echo "🚀 Starting AWS S3 + IAM Setup for Kalshi Weather App"
echo ""

# Step 1: Set bucket name
BUCKET_NAME="kalshi-weather-data-2025-11-26"
echo "📦 Bucket name: $BUCKET_NAME"
echo ""

# Step 2: Create S3 bucket
echo "Creating S3 bucket..."
aws s3 mb s3://$BUCKET_NAME --region us-east-1
echo "✓ Bucket created"
echo ""

# Step 3: Create IAM user
echo "Creating IAM user..."
aws iam create-user --user-name heroku-kalshi-weather-app || echo "User may already exist"
echo "✓ User created (or already exists)"
echo ""

# Step 4: Create policy
echo "Creating IAM policy..."
cat > /tmp/s3-policy.json <<EOF
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::${BUCKET_NAME}/*",
                "arn:aws:s3:::${BUCKET_NAME}"
            ]
        }
    ]
}
EOF

# Try to create policy (may already exist)
aws iam create-policy \
    --policy-name KalshiWeatherS3Access \
    --policy-document file:///tmp/s3-policy.json 2>/dev/null || echo "Policy may already exist"

# Get policy ARN
POLICY_ARN=$(aws iam list-policies --query 'Policies[?PolicyName==`KalshiWeatherS3Access`].Arn' --output text)
echo "✓ Policy created: $POLICY_ARN"
echo ""

# Step 5: Attach policy to user
echo "Attaching policy to user..."
aws iam attach-user-policy \
    --user-name heroku-kalshi-weather-app \
    --policy-arn $POLICY_ARN || echo "Policy may already be attached"
echo "✓ Policy attached"
echo ""

# Step 6: Create access key
echo "Creating access key..."
ACCESS_KEY_OUTPUT=$(aws iam create-access-key --user-name heroku-kalshi-weather-app)
ACCESS_KEY_ID=$(echo $ACCESS_KEY_OUTPUT | jq -r '.AccessKey.AccessKeyId')
SECRET_ACCESS_KEY=$(echo $ACCESS_KEY_OUTPUT | jq -r '.AccessKey.SecretAccessKey')

echo ""
echo "================================================================"
echo "🔑 CREDENTIALS GENERATED - SAVE THESE NOW!"
echo "================================================================"
echo ""
echo "AWS_ACCESS_KEY_ID=$ACCESS_KEY_ID"
echo "AWS_SECRET_ACCESS_KEY=$SECRET_ACCESS_KEY"
echo "S3_BUCKET_NAME=$BUCKET_NAME"
echo ""
echo "================================================================"
echo ""

# Step 7: Set Heroku config
echo "Setting Heroku config variables..."
heroku config:set AWS_ACCESS_KEY_ID=$ACCESS_KEY_ID
heroku config:set AWS_SECRET_ACCESS_KEY=$SECRET_ACCESS_KEY
heroku config:set S3_BUCKET_NAME=$BUCKET_NAME
heroku config:set USE_S3=true

echo ""
echo "✓ Heroku config set"
echo ""

# Step 8: Display summary
echo "================================================================"
echo "✅ SETUP COMPLETE!"
echo "================================================================"
echo ""
echo "Next steps:"
echo "1. Deploy to Heroku: git push heroku heroku-deploy:main"
echo "2. Restart worker: heroku restart"
echo "3. Check logs: heroku logs --tail"
echo "4. Verify S3: aws s3 ls s3://$BUCKET_NAME/"
echo ""
echo "Your observation_times.txt will now persist in S3!"
echo "================================================================"
