# Copy to deploy/gcp/config.sh and fill in. It holds no secrets, but isn't committed.
PROJECT=                       # your Google Cloud project ID
REGION=europe-west1            # where the app and all data live
OPERATOR_NAME=                 # shown on the privacy page
CONTACT_EMAIL=
OWNER_EMAIL=                   # the account that may use its own Intervals.icu API key
INTERVALS_CLIENT_ID=           # empty until Intervals.icu has approved your app
PERSON_MONTHLY_USD=3
APP_MONTHLY_USD=25
AI_ZERO_RETENTION=1            # see deploy/.env.example
