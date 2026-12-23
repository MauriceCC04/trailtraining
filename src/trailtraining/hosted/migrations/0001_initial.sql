-- Everything a person owns hangs off users and is removed with ON DELETE CASCADE.
-- ai_spend is the one exception: amounts stay, without the person, so that deleting an
-- account can't reset the app's monthly spending cap.

CREATE TABLE users (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email           text NOT NULL UNIQUE CHECK (email = lower(email)),
    password_hash   text NOT NULL,
    is_owner        boolean NOT NULL DEFAULT false,
    timezone        text NOT NULL DEFAULT 'UTC',
    goal            text NOT NULL DEFAULT '' CHECK (length(goal) <= 500),
    lifestyle_notes text NOT NULL DEFAULT '' CHECK (length(lifestyle_notes) <= 1000),
    plan_days       smallint NOT NULL DEFAULT 7 CHECK (plan_days IN (7, 14, 21, 28)),
    consented_at    timestamptz NOT NULL,
    consent_version text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Only hashes of session and reset tokens are stored: a copy of the database can't sign in.
CREATE TABLE sessions (
    token_hash bytea PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL
);
CREATE INDEX sessions_user ON sessions (user_id);

CREATE TABLE password_resets (
    token_hash bytea PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);

-- Keys are keyed hashes of an email or IP address, never the address itself.
CREATE TABLE auth_attempts (
    key          bytea NOT NULL,
    attempted_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX auth_attempts_key ON auth_attempts (key, attempted_at);

CREATE TABLE oauth_states (
    state_hash bytea PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    verifier   text NOT NULL,
    expires_at timestamptz NOT NULL
);

CREATE TABLE intervals_connections (
    user_id          uuid PRIMARY KEY REFERENCES users ON DELETE CASCADE,
    kind             text NOT NULL CHECK (kind IN ('oauth', 'api_key')),
    secret_encrypted bytea NOT NULL,
    athlete_id       text NOT NULL,
    athlete_name     text NOT NULL DEFAULT '',
    from_strava      integer NOT NULL DEFAULT 0, -- how many were left out, to explain gaps
    connected_at     timestamptz NOT NULL DEFAULT now(),
    last_synced_at   timestamptz
);

CREATE TABLE activities (
    user_id              uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    id                   text NOT NULL,
    name                 text,
    sport_type           text,
    start_date           text,
    start_date_local     timestamp NOT NULL,
    distance             double precision,
    moving_time          integer NOT NULL,
    elapsed_time         integer,
    total_elevation_gain double precision,
    average_heartrate    double precision,
    max_heartrate        double precision,
    source               text,
    device_name          text,
    hr_histogram         jsonb,
    PRIMARY KEY (user_id, id),
    -- Strava's API policy doesn't allow its data to be given to an AI, so none is stored.
    CONSTRAINT no_strava CHECK (source IS NULL OR upper(source) <> 'STRAVA')
);
CREATE INDEX activities_user_day ON activities (user_id, start_date_local);

CREATE TABLE wellness_days (
    user_id       uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    day           date NOT NULL,
    sleep_seconds integer,
    resting_hr    smallint,
    hrv           smallint,
    extra         jsonb NOT NULL DEFAULT '{}',
    PRIMARY KEY (user_id, day)
);

CREATE TABLE plans (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    plan       jsonb NOT NULL,
    evaluation jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX plans_user ON plans (user_id, created_at DESC);

CREATE TABLE chats (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    title      text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chats_user ON chats (user_id, updated_at DESC);

CREATE TABLE chat_messages (
    id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    chat_id uuid NOT NULL REFERENCES chats ON DELETE CASCADE,
    role    text NOT NULL CHECK (role IN ('user', 'assistant')),
    content text NOT NULL,
    lookups jsonb NOT NULL DEFAULT '[]'
);
CREATE INDEX chat_messages_chat ON chat_messages (chat_id, id);

CREATE TABLE jobs (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id      uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    kind         text NOT NULL CHECK (kind IN ('sync', 'plan', 'chat')),
    status       text NOT NULL DEFAULT 'running'
                 CHECK (status IN ('running', 'done', 'failed', 'cancelled')),
    step         text NOT NULL DEFAULT '',
    error        text NOT NULL DEFAULT '',
    hint         text NOT NULL DEFAULT '',
    started_at   timestamptz NOT NULL DEFAULT now(),
    heartbeat_at timestamptz NOT NULL DEFAULT now(),
    finished_at  timestamptz
);
-- One sync or plan at a time, plus one answer at a time, per person.
CREATE UNIQUE INDEX jobs_one_running ON jobs (user_id, (kind = 'chat')) WHERE status = 'running';
CREATE INDEX jobs_user ON jobs (user_id, started_at DESC);

CREATE TABLE ai_spend (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    uuid REFERENCES users ON DELETE SET NULL,
    kind       text NOT NULL,
    held_usd   numeric(12, 6) NOT NULL CHECK (held_usd >= 0),
    spent_usd  numeric(12, 6) CHECK (spent_usd >= 0), -- NULL until the work ends
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ai_spend_month ON ai_spend (created_at);
CREATE INDEX ai_spend_user ON ai_spend (user_id, created_at);
