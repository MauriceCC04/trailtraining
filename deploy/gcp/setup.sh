#!/usr/bin/env bash
# Once: creates the database, secrets and permissions. Safe to run again; it skips what
# exists. The database costs money from the moment it is created.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

exists() { "$@" >/dev/null 2>&1; }

secret() { # name, value on stdin
  exists gcloud secrets describe "$1" ||
    gcloud secrets create "$1" --replication-policy=user-managed --locations="$REGION"
  gcloud secrets versions add "$1" --data-file=- >/dev/null
  echo "Stored secret $1"
}
has_value() { exists gcloud secrets versions describe latest --secret="$1"; }
ask() { # secret name, question
  has_value "$1" && return
  local value
  read -rsp "$2: " value; echo
  [[ -n "$value" ]] || { echo "Nothing entered." >&2; exit 1; }
  printf %s "$value" | secret "$1"
}

gcloud services enable run.googleapis.com sqladmin.googleapis.com secretmanager.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com

exists gcloud artifacts repositories describe "$REPOSITORY" --location="$REGION" ||
  gcloud artifacts repositories create "$REPOSITORY" --location="$REGION" --repository-format=docker

exists gcloud iam service-accounts describe "$ACCOUNT" ||
  gcloud iam service-accounts create "$SERVICE" --display-name="TrailTraining web app"

# No network is authorised, so only the app can reach the database. Backups are kept for
# 7 days, as the privacy page says.
exists gcloud sql instances describe "$INSTANCE" ||
  gcloud sql instances create "$INSTANCE" --region="$REGION" --database-version=POSTGRES_17 \
    --edition=enterprise --tier=db-f1-micro --storage-size=10 --ssl-mode=ENCRYPTED_ONLY \
    --backup --backup-start-time=03:00 --retained-backups-count=7 \
    --retained-transaction-log-days=7 --deletion-protection
exists gcloud sql databases describe trail --instance="$INSTANCE" ||
  gcloud sql databases create trail --instance="$INSTANCE"

if ! has_value trail-database-url; then
  password="$(openssl rand -hex 24)"
  gcloud sql users create trail --instance="$INSTANCE" --password="$password"
  printf %s "postgresql://trail:$password@/trail?host=/cloudsql/$CONNECTION" | secret trail-database-url
fi
has_value trail-encryption-keys ||
  printf %s "k$(date +%Y%m%d):$(openssl rand -base64 32)" | secret trail-encryption-keys
if ! has_value trail-signup-code; then
  code="$(openssl rand -hex 6)"
  printf %s "$code" | secret trail-signup-code
  echo "Invitation code for new accounts: $code"
fi
ask trail-openrouter-key "OpenRouter API key"
[[ -z "${INTERVALS_CLIENT_ID:-}" ]] || ask trail-intervals-secret "Intervals.icu client secret"

gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$ACCOUNT" \
  --role=roles/cloudsql.client --condition=None >/dev/null
for name in database-url encryption-keys signup-code openrouter-key intervals-secret; do
  if exists gcloud secrets describe "trail-$name"; then
    gcloud secrets add-iam-policy-binding "trail-$name" --member="serviceAccount:$ACCOUNT" \
      --role=roles/secretmanager.secretAccessor >/dev/null
  fi
done

echo
echo "Ready. Next: deploy/gcp/deploy.sh"
echo "Redirect address to register with Intervals.icu: $PUBLIC_URL/connect/intervals/callback"
