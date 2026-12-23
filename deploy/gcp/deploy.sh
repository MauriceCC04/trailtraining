#!/usr/bin/env bash
# Builds the image and puts it online. Database changes are applied when it starts.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

tag="$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)"
gcloud builds submit --tag "$IMAGE:$tag" .

secrets="DATABASE_URL=trail-database-url:latest,ENCRYPTION_KEYS=trail-encryption-keys:latest"
secrets+=",SIGNUP_CODE=trail-signup-code:latest,OPENROUTER_API_KEY=trail-openrouter-key:latest"
if [[ -n "${INTERVALS_CLIENT_ID:-}" ]]; then
  secrets+=",INTERVALS_CLIENT_SECRET=trail-intervals-secret:latest"
fi

# "^|^" makes | the separator, so names may contain commas.
vars="^|^PUBLIC_URL=$PUBLIC_URL|OPERATOR_NAME=$OPERATOR_NAME|CONTACT_EMAIL=$CONTACT_EMAIL"
vars+="|OWNER_EMAIL=${OWNER_EMAIL:-}|INTERVALS_CLIENT_ID=${INTERVALS_CLIENT_ID:-}"
vars+="|PERSON_MONTHLY_USD=${PERSON_MONTHLY_USD:-3}|APP_MONTHLY_USD=${APP_MONTHLY_USD:-25}"
vars+="|AI_ZERO_RETENTION=${AI_ZERO_RETENTION:-1}|PROXY_HOPS=1|DB_POOL_MAX=5"

# --no-cpu-throttling: plans go on after the request that started them has ended.
gcloud run deploy "$SERVICE" --image="$IMAGE:$tag" --region="$REGION" \
  --service-account="$ACCOUNT" --add-cloudsql-instances="$CONNECTION" \
  --set-secrets="$secrets" --set-env-vars="$vars" \
  --cpu=1 --memory=1Gi --no-cpu-throttling --min-instances=0 --max-instances=2 \
  --concurrency=40 --timeout=600 --allow-unauthenticated

curl --fail --silent --show-error "$PUBLIC_URL/health" && echo
echo "Online at $PUBLIC_URL"
