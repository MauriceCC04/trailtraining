# Shared by setup.sh and deploy.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ ! -f deploy/gcp/config.sh ]]; then
  echo "Copy deploy/gcp/config.example.sh to deploy/gcp/config.sh and fill it in first." >&2
  exit 1
fi
# shellcheck source=config.example.sh
source deploy/gcp/config.sh
: "${PROJECT:?set PROJECT in deploy/gcp/config.sh}" "${REGION:?set REGION}"
: "${OPERATOR_NAME:?set OPERATOR_NAME}" "${CONTACT_EMAIL:?set CONTACT_EMAIL}"

export CLOUDSDK_CORE_PROJECT="$PROJECT"
SERVICE=trailtraining
INSTANCE=trailtraining
REPOSITORY=trailtraining
ACCOUNT="$SERVICE@$PROJECT.iam.gserviceaccount.com"
CONNECTION="$PROJECT:$REGION:$INSTANCE"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPOSITORY/web"
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
PUBLIC_URL="https://$SERVICE-$NUMBER.$REGION.run.app"
