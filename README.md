# trailtraining

![CI](https://github.com/MauriceCC04/trailtraining/actions/workflows/ci.yml/badge.svg)

A local-first Python CLI that turns your Intervals.icu data (or Strava and Garmin) into auditable coaching artifacts for any endurance goal (running, trail, cycling, swimming, triathlon, hiking, rowing, skiing, or just getting fitter): structured plans, deterministic evaluation, readiness forecasting, soft rubric-based review, iterative revision, and calendar export.

Most AI coaching tools are generic and unverifiable. `trailtraining` is an attempt to build something better: every output is grounded in local data, checked against explicit constraints, and revisable from its own evaluation report.

→ **No API keys needed to inspect the artifact shapes.** Check out [`demo/`](demo), or score the demo plan locally right after installing:

```bash
trailtraining eval-coach --input demo/plans/coach_brief_training-plan.json --rollups demo/rollups/combined_rollups.json
```

---

## How it works

```
Intervals.icu / Strava / Garmin
        │
        ▼
   local ingestion
        │
        ▼
  combine → combined_summary.json
          → combined_rollups.json
          → formatted_personal_data.json
        │
        ▼
  deterministic forecast (readiness + overreach risk)
        │
        ▼
  coach --prompt training-plan [--plan-days 7|14|21|28]
        │
        ├──► coach_brief_training-plan.json / .txt
        │
        ▼
  eval-coach [--soft-eval] [--soft-eval-runs N] [--skip-synthesis]
        │
        ├──► eval_report.json
        │
        ▼
  revise-plan [--auto-reeval]
        │
        ├──► revised-plan.json / .txt
        ├──► revised-plan-comparison.json
        ├──► selected-plan.json / .txt
        ├──► revised-plan-reeval.json     ← delta score (with --auto-reeval)
        │
        ▼
  plan-to-ics  ──► training-plan.ics → Calendar.app
```

The pipeline is directional:

**ingest → forecast → generate → evaluate → revise/select → export**

Generated plans are treated as first drafts, not final answers.

---

## One-shot workflow

If you want the whole planning loop in one command:

```bash
trailtraining --profile alice run-training-cycle
```

That unified command runs the equivalent of:

```bash
trailtraining --profile alice run-all-intervals
trailtraining --profile alice forecast
trailtraining --profile alice coach --prompt training-plan --plan-days 28
trailtraining --profile alice eval-coach --soft-eval --soft-eval-runs 2
trailtraining --profile alice revise-plan --auto-reeval
trailtraining --profile alice eval-coach --input ~/TrailTraining/alice/.data/prompting/revised-plan.json --soft-eval
```

It also preserves separate original and revised evaluation artifacts so you can compare them directly.

---

## What the load model does

Load is measured in **effort-hours**: `1.0` = one hour of easy aerobic effort.

```text
training_load_hours = moving_time_hours × effort_factor
```

The effort factor is scored once per activity when your data is combined, and stored on the activity in `combined_summary.json` (`training_load_hours`, `load_factor`, `load_basis`, `intensity_hrr`), so every report uses the same numbers:

* **With heart rate**: intensity is your share of heart-rate reserve, `(avg HR − resting HR) / (max HR − resting HR)`, weighted with the TRIMP curve so hard efforts count disproportionately more. Roughly: recovery jog 0.6, easy run 1.0, threshold 2.1, VO2max work 2.6 effort-hours per hour.
* **Without heart rate**: a per-sport default that assumes easy-to-moderate effort on the same scale (run 1.0, trail run 1.1, ride 0.8, hike 0.75, walk 0.45, strength 0.6, yoga 0.3, ...).
* **Your heart-rate range**: set `TRAILTRAINING_MAX_HR` and `TRAILTRAINING_RESTING_HR` in your profile if you know them. Otherwise max HR is estimated from your activity peaks (98th percentile, so one sensor spike doesn't count) and resting HR from the median of recent wellness days. `doctor` shows the values in use and where they came from.

That raw daily load is then used in two places:

1. **Forecast scoring**

   * readiness / overreach risk use recent 7-day load against a prior rolling 7-day baseline
   * windows are calendar days: days with no activity and no wellness data count as zero load
   * this is the main deterministic scoring input today

2. **Load model state**

   * **ATL** = short-term fatigue proxy
   * **CTL** = longer-term fitness/base proxy
   * **TSB** = freshness proxy, computed as `CTL - ATL`

ATL and CTL are modeled as exponentially weighted moving averages of daily `training_load_hours`, with default time constants:

* **ATL:** 7 days
* **CTL:** 42 days
* **TSB:** `CTL - ATL`

This means the project supports both:

* a simple, interpretable rolling-baseline forecast score
* a classic endurance load-model state for downstream analysis and prompting

---

## Engineering decisions worth noting

**Deterministic constraints before generation.** Ramp rate, hard-day spacing, and rest structure are enforced mathematically on the output — not left to the model's judgment. The model sees the constraints in its context; if it still violates them, guardrails correct in-place.

**Two-stage evaluation.** `eval-coach` runs deterministic checks (ramp %, consecutive hard days, citation coverage). With `--soft-eval`, a second model acts as an independent judge using a rubric-driven schema — strengths, concerns, marker-level evidence. The soft evaluator should be a different model family than the generator to avoid shared blind spots.

**Per-rubric batch evaluation.** The soft evaluator runs one LLM call per rubric group rather than one monolithic call across all 18+ markers. This eliminates inter-marker anchoring bias — early marker scores no longer pull later ones toward them. `goal_alignment` and `plan_coherence` are batched together (load and goal logic are related); `caution_proportionality` is isolated because it is the hardest to score consistently. Rubric scores are always derived from marker averages, never asked for separately.

**Parallel batch execution.** Rubric batch calls run concurrently by default via a thread pool, cutting soft-eval wall-clock time roughly in half. Disable with `--no-parallel-batches` for debugging or tight rate limits.

**Synthesis skip for fast iteration.** `--skip-synthesis` skips the final narrative LLM call during soft evaluation. Strengths, concerns, and improvements are derived locally from marker scores instead. This saves one LLM call per eval cycle when you only need scores — for example, when piping directly into `revise-plan`.

**Observation-before-score.** Each marker result requires an `observation` field — a plain-language description of what the model sees in the plan — before it may assign a score. This makes scoring decisions auditable and catches lazy scoring where a model would anchor on a number without reading the plan.

**Revision is a revise-and-select step.** `revise-plan` takes the original plan and its eval report and produces a revised candidate, then records pairwise comparison metadata. `revised-plan.json` is always the revised artifact; `selected-plan.json` stores whichever plan the pairwise judge preferred, which may be the original. With `--auto-reeval`, the revised plan is immediately re-evaluated against the deterministic constraint engine, a `delta_score` is computed, and a warning is printed if the revision made things worse. Generate → critique → revise → re-check is the intended loop, not a nice-to-have.

**Inter-rater reliability measurement.** `--soft-eval-runs N` runs the soft evaluator N times with temperature > 0 and reports per-marker score variance. Markers with standard deviation above 0.5 on a 1–5 scale are flagged in the report — high variance signals a rubric definition that is too ambiguous to score consistently and may need tightening.

**Lifestyle constraints separated from race goals.** Schedule and access constraints (e.g. "weekdays road only, one mountain day on weekends") are stored in `TRAILTRAINING_LIFESTYLE_NOTES` separately from `TRAILTRAINING_PRIMARY_GOAL`. The coach sees both during generation and plans accordingly. The soft evaluator also sees the constraints, so it scores the plan against the best plan possible *given* those constraints — not against an unconstrained ideal. Without this separation, a plan perfectly designed for your life could score 70–80 because the evaluator penalizes weekday road runs as "not trail-specific enough".

**Structured contracts throughout.** Artifacts are validated with strict Pydantic models. The LLM is prompted with a JSON schema and the output is validated on the way out — malformed responses trigger a repair pass before anything is saved.

**Graceful degradation.** The pipeline runs on activity-only data and improves when sleep, HRV, or resting HR are available. Missing recovery telemetry is surfaced explicitly in the output rather than silently omitted.

---

## Setup

**Requirements:** Python 3.10+ and a free [Intervals.icu](https://intervals.icu) account with your watch connected. Its API key is the only key you need. An OpenRouter API key is needed for the AI commands (`chat`, `coach`, evaluation). Strava and Garmin sign-ins are optional.

**Install once with [pipx](https://pipx.pypa.io)** so `trailtraining` works from any folder, without activating a virtual environment:

```bash
brew install pipx && pipx ensurepath                       # or: python3 -m pip install --user pipx
pipx install git+https://github.com/MauriceCC04/trailtraining.git
pipx upgrade trailtraining                                  # later, to update
```

For development, install from a clone instead:

```bash
git clone https://github.com/MauriceCC04/trailtraining.git
cd trailtraining
pipx install --editable .   # or: python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

Then set up a profile:

```bash
trailtraining --profile alice init          # asks for your Intervals.icu key and checks that it works
trailtraining --profile alice today         # downloads your data and shows your day
trailtraining --profile alice doctor        # if anything is wrong: checks everything, tells you the next command
eval "$(trailtraining completion zsh)"      # optional: tab completion (bash and fish too)
```

Then tell it what you're training for, in your own words and for any sport:

```bash
trailtraining goal set "Gran fondo 160 km, 2500 m climbing, June 14 2027, 8 h/week"
```

`trailtraining use alice` makes `alice` the default, so you can drop `--profile alice` from every command (with only one profile it's picked automatically).

### Where your activities come from

**Intervals.icu (default).** Connect COROS, Garmin, Polar, Suunto or another brand under Settings > Connections on intervals.icu, and use "Download old data" there for older sessions. Copy the API key from Settings > Developer Settings.

**Strava (optional).** Only needed when your activities can't reach Intervals.icu from your watch or a file. `trailtraining connect` sets it up step by step: it can share a Strava app that someone else on this computer already uses, or walks you through creating one. Two things to know: the owner of a Strava API app needs a paid Strava subscription, and [Strava's API policy](https://www.strava.com/legal/api_policy) doesn't allow its data to be given to an AI, so `coach` warns you if your activities come from Strava.

One source is used at a time. By default (`auto`), someone who already uses Strava switches to Intervals.icu once it has at least 90% of their recent sessions; `run-all` and `doctor` say which source is used and why. To choose yourself: `trailtraining config set TRAILTRAINING_ACTIVITY_SOURCE intervals` (or `strava`).

### Where everything lives

Everything goes in one folder you can see in Finder, with one subfolder per person:

```
~/TrailTraining/
├── settings.env          ← shared by everyone: OpenRouter key, models, Strava app (optional)
├── alice/
│   ├── settings.env      ← alice's own keys, heart rate, diet notes
│   ├── goals.json        ← what alice is training for (`goal set`)
│   ├── Reports/          ← the files to open: report.html, today.txt, status.txt,
│   │                        fueling.txt, training-plan.txt, training-plan.ics, *.md
│   └── .data/            ← downloads, databases and working files (hidden; leave it alone)
└── bob/
    └── ...
```

`trailtraining open` opens your Reports folder (`open data`, `open settings` for the others). Set `TRAILTRAINING_HOME` to put the folder somewhere else, such as iCloud Drive.

Several people on one computer:

```bash
trailtraining profiles                     # who's set up, and which one is active
trailtraining use bob                      # switch the default
trailtraining today --all                  # everyone's day (also: status --all, report --all)
trailtraining schedule install --all       # one morning job for everyone
trailtraining schedule remove --all        # stop it
trailtraining config set OPENROUTER_API_KEY sk-... --shared   # one key for everyone
```

**Upgrading from an older version?** Older versions kept settings in `~/.trailtraining/profiles/` and data in `~/trailtraining-data/` (or wherever `TRAILTRAINING_BASE_DIR` pointed). Those keep working, and `doctor` reminds you to move them:

```bash
trailtraining migrate --dry-run   # shows what will move; changes nothing
trailtraining migrate             # moves it after you confirm
```

It moves each profile's data folder (renaming, not copying), puts identical keys in the shared `settings.env`, copies readable files into `Reports/`, keeps the old settings as `<name>.env.migrated`, and lists leftover folders for you to check. It never deletes anything.

## Ask questions about your training

```bash
trailtraining chat                                      # opens a chat window in your browser
trailtraining chat "Was October harder than November?"  # one question, answered in the terminal
trailtraining chat --terminal                           # a conversation in the terminal
```

The AI looks things up while it answers: sessions, totals, comparisons, sleep, readiness, your plan and goals. The app does the calculations, and each answer in the window shows what was checked. It can't change anything. The window runs only on your computer, conversations are saved in your data folder, and `TRAILTRAINING_CHAT_MODEL` picks a different model from the one used for plans.

The chat only uses activities that reached Intervals.icu from your watch or a file, never Strava data (see [Where your activities come from](#where-your-activities-come-from)).

## Hosted web app

The same engine as a website for several people: each person creates an account, connects Intervals.icu, gets a plan and can chat with their data. It runs on FastAPI and Postgres in Docker. The CLI above doesn't need any of it.

### Try it on your computer

You need Docker and an [OpenRouter key](https://openrouter.ai/settings/keys).

```bash
cp deploy/.env.example deploy/.env      # then fill in the required values
docker compose build
docker compose run --rm --no-deps web python -m trailtraining.hosted.admin new-key   # paste into ENCRYPTION_KEYS
docker compose up                       # http://localhost:8000
```

Create an account with the `OWNER_EMAIL` address to connect with your own Intervals.icu API key.

### Connecting Intervals.icu for other people

The [Intervals.icu API terms](https://www.intervals.icu/api-terms/) don't let an app with several users collect their API keys: they have to connect through Intervals.icu's own sign-in. [Register the app](https://intervals.icu/oauth/apply) with the redirect address `<PUBLIC_URL>/connect/intervals/callback`, then set `INTERVALS_CLIENT_ID` and `INTERVALS_CLIENT_SECRET`. Until that is approved, only the owner can connect.

There is no Strava option, because [Strava's API policy](https://www.strava.com/legal/api_policy) doesn't allow its data to be given to an AI. Activities that reached Intervals.icu through Strava are left out, and the database refuses to store them.

### Put it online (Google Cloud)

The scripts use Cloud Run for the app, Cloud SQL for Postgres and Secret Manager for the keys. You need a project with billing and the [`gcloud` command](https://cloud.google.com/sdk/docs/install), or open the repository in Cloud Shell.

```bash
gcloud auth login
cp deploy/gcp/config.example.sh deploy/gcp/config.sh   # then fill it in
deploy/gcp/setup.sh     # once: database, secrets, permissions
deploy/gcp/deploy.sh    # now and after every change
```

The smallest database costs about $10 a month from the moment `setup.sh` creates it. The app itself only costs money while it is used. The spending cap below covers AI only, so also set a [budget alert](https://cloud.google.com/billing/docs/how-to/budgets) for the project.

### How it protects people

| | |
|---|---|
| Accounts | Passwords are hashed with Argon2id. Sessions are random tokens in an HttpOnly cookie, stored as hashes, for 30 days. Sign-in attempts are limited per email and per address. New accounts need an invitation code and explicit agreement to the use of health data. |
| Credentials | Intervals.icu tokens and keys are encrypted with AES-256-GCM. The key isn't in the database, and each value is bound to its owner. |
| Separation | Every sync, plan and answer runs in its own process and temporary folder with one person's data. That process has no access to the database or the encryption keys. |
| Deletion | Settings has "Delete my training data" and "Delete my account". Both ask for the password, take effect at once, stop running work and end the app's access at Intervals.icu. Backups expire after 7 days. |
| Spending | Per person ($3) and for the whole app ($25) per month, set with `PERSON_MONTHLY_USD` and `APP_MONTHLY_USD`. The most a call could cost is set aside before it starts, so requests at the same time can't pass the cap together. As a second limit, set a credit limit on the OpenRouter key itself. |
| AI providers | Requests go only to providers that don't train on the data and, with `AI_ZERO_RETENTION=1`, don't keep it. |

Before you invite people you don't know, have the privacy page (`src/trailtraining/hosted/static/privacy.html`) checked against the law where you and they live. Health data has stricter rules, for example in the EU and UK. If data or keys may have leaked, the Intervals.icu terms ask you to tell them within 24 hours.

### Running it

The app has no email service, so you send password links yourself:

```bash
python -m trailtraining.hosted.admin reset-link anna@example.com   # works once, for 24 hours
python -m trailtraining.hosted.admin spending                      # this month, per person
python -m trailtraining.hosted.admin reencrypt                     # after putting a new key first in ENCRYPTION_KEYS
```

With Docker Compose, put `docker compose exec web` in front. On Google Cloud, `gcloud run jobs` can run the same command with the app's image and secrets; what it prints appears in the job's log.

### How it fits together

```
browser ── FastAPI (app.py) ── Postgres
               │                 accounts, encrypted credentials, activities,
               │                 wellness, plans, chats, jobs, spending
               └─ one process per job (worker.py)
                    sync   Intervals.icu → activities and wellness
                    plan   sync if needed → forecast → coach → rule check
                    chat   look-ups on the person's data → streamed answer
```

Everything is in `src/trailtraining/hosted`; the tables are in `migrations/0001_initial.sql`.

## Goals (any sport)

The coach plans for **your** goal, not a built-in sport template. Describe it once:

```bash
trailtraining goal set "Ironman 70.3 in June 2027, sub 5:30, 10 h/week, weak swimmer"
trailtraining goal add --priority B "Half marathon on March 8 2027"   # tune-up event
trailtraining goal show                                              # what the coach will use
trailtraining goal remove 2 / goal clear
```

`goal set` asks the AI (the evaluation model, so it's cheap) to turn your words into a structured goal: sports, event type, date, distance or legs, climbing, target, hours and days per week, experience and notes. It asks up to three follow-up questions if something important is missing, shows the result, and saves it as `goals.json` next to your settings after you confirm. `--no-ai` uses the built-in reader instead, which understands common goals (marathons, gran fondos, centuries, triathlon distances, swim races, treks, "get fitter"). An existing `TRAILTRAINING_PRIMARY_GOAL` still works and is read the same way.

Everything follows from the structured goal:

* **Coach instructions**: one sport-neutral coach prompt, plus sport notes from a small reference table (`src/trailtraining/sports.py`: key sessions, intensity measures, event demands, long-session caps). Running, trail, cycling, swimming, triathlon, multisport, hiking, rowing and cross-country skiing have entries; anything else uses the generic endurance entry. Adding a sport is one entry in that file.
* **Goal brief** in every AI prompt: the event and its date, training phase, what the event demands, an expected duration from your recent sessions, your time budget, how much of your recent training is in the goal's sports, and how to treat other events.
* **Plans** name each day's sport (`"sport": "ride"`) and write sessions in that sport's terms: long ride, threshold swim set, power hike.
* **Activity labels**: sessions outside your goal's sports are tagged cross-training; a 3-hour ride isn't counted as a hard day for a cyclist.
* **Event readiness** checks the right things: longest ride vs. event duration for a fondo, longest run for a marathon, climbing for hilly events, swim frequency and each leg for a triathlon, plus a taper check.
* **Plan evaluation**: rubric markers are generated from the sport and the goal (e.g. `ride_specificity`, `discipline_balance`, `time_budget_fit`).
* **Seasons**: rank goals A / B / C. The main goal is the next A goal; B events get a short freshen-up and C events are trained through. When a goal is over, the next one takes over.

`--style` on `coach` and `run-training-cycle` still forces a sport profile (`run`, `trail`, `ride`, `swim`, `triathlon`, ...; `trailrunning` still works).

## Everyday use

```bash
trailtraining today      # update data, readiness, today's session + advice, fueling
trailtraining status     # trends, intensity mix, plan vs actual, race checks, flags
trailtraining report     # HTML report with charts, opens in your browser
trailtraining fuel       # fueling targets for the upcoming plan days
trailtraining schedule install --time 06:30   # run `today` every morning (notification + Reports/today.txt)
```

`today` prints something like:

```text
Monday 21 December 2026 · data through 2026-12-20

Readiness 64/100 (steady) · overreach risk 44/100 (moderate)
Today: tempo 50 min - Tempo intervals
  3 x 10 min at threshold, 3 min easy between
  -> Go as planned.
Fuel: Higher-carb day: 6-10 g/kg carbs (~420-700 g); during: 30-60 g carbs/h
Tomorrow: easy 45 min
Yesterday: long 110 min planned -> done (112 min)
```

It never starts an interactive sign-in, and if a download fails it says so and uses the data already saved. `--no-fetch` skips the download.

### Training status

`status` is computed in code (no AI) from the last 12 weeks:

* **Fitness, fatigue and form** (CTL / ATL / TSB in effort-hours) and whether form is fresh, neutral, productive fatigue or very tired
* **Load**: last 7 days vs your 4-week average (acute:chronic ratio), weekly ramp, training monotony and strain
* **Intensity mix**: share of easy / moderate / hard time (time in each heart-rate zone when available), with a flag when less than ~70% is easy
* **Consistency**: weeks with 3+ sessions and your current streak
* **Wellness**: sleep, resting HR, weight trend, and how you rated fatigue, soreness, stress, mood, motivation and injury in Intervals.icu (1 = best, 4 = worst)
* **Plan vs actual**: sessions done / partial / missed, key sessions, training on rest days
* **Race readiness** when your goal has a date: weeks to go, phase, longest run and biggest climbing week vs common targets for the race distance and elevation, taper check
* **Flags** for load spikes, steep ramps, monotony, a hard intensity mix, logged injuries, poor self-ratings, stale data, and a possible under-fueling pattern (weight falling while training continues and recovery worsens)

Every activity is labelled (recovery, easy, steady, long, tempo, intervals, race, strength, cross-training, with a `vert` tag for big climbing days). `status --explain` asks the AI coach to interpret the report, and the AI planner receives the same report so it can respond to missed sessions and flags.

### Weekly volume: based on your hard weeks

A plan's first week is capped so volume can't jump. The cap comes from your **hard weeks**, so a planned easy week doesn't shrink the next plan:

* Finished weeks (Mon-Sun) from the last 12 are split into hard and easy (hard = at least 70% of a typical bigger week).
* Reference = the highest average of **3 consecutive hard weeks**, at most 15% above your latest 3 hard weeks, so an old peak can't set today's cap. One unusually big week counts only partly.
* Coming from a hard week: reference + ramp % (10%, or 5% without sleep/HRV data). After 1 easy week: 100%; after 2: 90%; 3: 75%; 4: 60%. After a longer break: 40%, or the last-7-days rule if higher. With less than 4 weeks of history, the last-7-days rule applies.
* When readiness is fatigued, overreach risk is high or you logged an injury, the stricter of the two rules applies.

Your hard:easy cycle (e.g. 3:1) is detected and used for week-by-week targets. Set it yourself with `trailtraining config set TRAILTRAINING_TRAINING_CYCLE 3:1` (`none` turns recovery-week targets off). Without a clear cycle, longer plans use 3:1.

### Nutrition

Fueling targets come from the **upcoming plan**, not last week, using sports-nutrition consensus ranges (ACSM / IOC):

* Daily carbohydrate band per planned day: lighter (3-5 g/kg), moderate (5-7), higher (6-10) or very high (8-12), nudged up the day before a long session
* Protein 1.2-2.0 g/kg spread over meals
* Session fueling: before, during (30-60 g carbs/h for 1-2.5 h, 60-90 g/h beyond, fluids and sodium on long days) and after
* Grams when your weight is known (Intervals.icu weight or `TRAILTRAINING_WEIGHT_KG`)
* Race-day fueling with a rough finish-time estimate from recent runs (or `TRAILTRAINING_RACE_HOURS`)

`coach --prompt meal-plan` turns the targets into meals with a weekly grocery list and batch-prep ideas, respecting `TRAILTRAINING_DIET_NOTES` (e.g. `"vegetarian, no nuts, 20 min cooking on weekdays"`). `coach --prompt race-fueling` writes a race-day plan with a rehearsal schedule. Calendar events include each day's fueling notes (`plan-to-ics --no-fuel` to leave them out).

Safety rules are built in: no calorie targets, deficits or weight-loss goals, no supplement stacks, and a suggestion to see a sports dietitian or doctor when the data suggests under-fueling. This is general guidance, not medical advice.

### Settings, costs and data

```bash
trailtraining config show                              # every setting, where it comes from, secrets masked
trailtraining config set TRAILTRAINING_MAX_HR 188      # edit the profile's settings.env safely
trailtraining usage                                    # AI calls, tokens and cost over the last 30 days
```

Each AI command ends with a line like `AI usage: 7 call(s) · 52,310 tokens in / 9,840 out · $0.083` (cost appears when OpenRouter reports it). `run-training-cycle` now does one soft-evaluation run per evaluation by default (`--soft-eval-runs 2` for inter-rater checks) and works with Garmin too (`--wellness-provider garmin`).

For more accurate effort on interval sessions, `run-all` also downloads per-second heart-rate data for each activity, gradually (about 100 activities per run from Intervals.icu, 40 from Strava; `TRAILTRAINING_STRAVA_STREAMS=0` turns it off). Only a compact histogram of time per heart-rate band is stored.

Settings load from `~/TrailTraining/<profile>/settings.env`, then the shared `~/TrailTraining/settings.env`; variables set in your shell win over both. `init` creates the file (`init --template` writes a commented template to fill in by hand). Values may be quoted, and `# comments` after a value are ignored:

```bash
# Strava (optional; `connect` fills these in)
STRAVA_CLIENT_ID="..."
STRAVA_CLIENT_SECRET="..."
STRAVA_REDIRECT_URI="http://127.0.0.1:5000/authorization"   # optional; change the port if 5000 is busy (macOS AirPlay uses it)

# Intervals.icu (or use Garmin equivalents)
INTERVALS_API_KEY="..."
INTERVALS_ATHLETE_ID="0"

OPENROUTER_API_KEY="sk-or-v1-..."
TRAILTRAINING_LLM_MODEL="openai/gpt-5.4-mini"              # default if unset
TRAILTRAINING_SOFT_EVAL_MODEL="anthropic/claude-haiku-4.5"  # default if unset

# Coaching preferences
TRAILTRAINING_PRIMARY_GOAL="21k trail race, 1500m elevation on September 15 2026"
TRAILTRAINING_LIFESTYLE_NOTES="Weekdays: road runs or cycling only. One long mountain day on Saturday or Sunday."
TRAILTRAINING_PLAN_DAYS="7"   # 7, 14, 21, or 28

# Heart rate (optional; estimated from your data if unset)
TRAILTRAINING_MAX_HR="188"
TRAILTRAINING_RESTING_HR="48"
```

**`TRAILTRAINING_PRIMARY_GOAL`** accepts any free-form description of your target. If it contains a recognisable date (e.g. `July 30 2026`, `2026-09-12`, `in April`), the CLI automatically computes weeks-to-race and injects a recommended training phase (base / build / peak / taper) into every generated plan.

**`TRAILTRAINING_LIFESTYLE_NOTES`** accepts schedule or access constraints that affect session placement. These are stored in the plan artifact (`meta.lifestyle_notes`), injected into the generation prompt so the coach respects them, and passed to the soft evaluator so it doesn't penalize constrained choices. Keep this separate from your race goal — the goal describes *what* you're training for, the lifestyle notes describe *when and where* you can train.

---

## Model selection

The pipeline uses two models: one for generation (`TRAILTRAINING_LLM_MODEL`) and one for evaluation (`TRAILTRAINING_SOFT_EVAL_MODEL`). These should be different model families to avoid the evaluator sharing the generator's blind spots.

As of March 2026:

**Generation model** — must support structured JSON output via OpenRouter's Responses API. In practice, this means **OpenAI models only** (`openai/gpt-5.4-mini`, `openai/gpt-5.4`, etc.). Non-OpenAI models (Gemini, Claude, DeepSeek) fall back to unstructured text through OpenRouter and produce malformed schemas that require expensive repair passes — or fail entirely on 28-day plans.

**Evaluation model** — less constrained because eval batch schemas are small and simple. Claude Haiku 4.5 (`anthropic/claude-haiku-4.5`) works reliably and is fast/cheap.

**Recommended configurations:**

| Config | Generator | Evaluator | Notes |
|---|---|---|---|
| **Reliable + cheap** | `openai/gpt-5.4-mini` | `anthropic/claude-haiku-4.5` | Built-in default. Structured output works on first call. |
| **Highest quality** | `openai/gpt-5.4`      | `anthropic/claude-haiku-4.5` | Better plan quality, same eval. |
| **Fast iteration** | `openai/gpt-5.4-mini` | `anthropic/claude-haiku-4.5` + `--skip-synthesis` | Skips narrative synthesis LLM call. |

---

## Typical workflows

### Manual workflow

```bash
trailtraining --profile alice init            # first time only: create the profile
trailtraining --profile alice doctor          # check setup; suggests the next command
trailtraining --profile alice run-all         # ingest + combine
trailtraining --profile alice forecast        # readiness + overreach risk
trailtraining --profile alice coach --prompt training-plan
trailtraining --profile alice eval-coach --soft-eval
trailtraining --profile alice revise-plan --auto-reeval
trailtraining --profile alice plan-to-ics     # export to calendar
```

### Intervals-backed end-to-end workflow

```bash
trailtraining --profile alice run-training-cycle
```

Other prompts: `recovery-status` (now interprets the training status), `meal-plan`, `session-review`, `race-fueling`.

### Plan dates

Plans start **tomorrow** by default, based on today's real date, not on the last day of your data. Use `--plan-start 2027-01-04` (or `today` / `tomorrow`, or `TRAILTRAINING_PLAN_START` in your profile) to choose another start. If your latest synced data is two or more days old, `forecast`, `coach` and `doctor` warn you and the plan records the gap in its data notes, so run `run-all-intervals` first for an up-to-date plan.

### Errors and troubleshooting

Errors print one line plus a hint saying what to run next. Add `--log-level DEBUG` to any command for full details, and `trailtraining --version` to see which version you have. Slow or rate-limited requests to Strava or Intervals.icu are retried automatically, with a message for each wait.

---

## Forecast outputs

The forecast artifact is deterministic and validated. It currently includes:

* readiness score + status
* overreach risk score + level
* recent 7-day load
* prior rolling 7-day load baseline mean / std
* resting HR, sleep, HRV 7d vs 28d comparisons
* recovery telemetry coverage notes
* ATL / CTL / TSB load-model state

This means you can inspect both:

* **why** the forecast scored readiness/risk the way it did
* **what** the athlete’s current load state looks like in a more classic endurance-training sense

---

## Signals and citations

The signal registry is the bridge between deterministic metrics and generated coaching text.

Signals include:

* `load.last7.*`
* `load.baseline28.*`
* `recovery.last7.*`
* `recovery.last28.sleep_hours_mean`
* `load.model.atl_hours`
* `load.model.ctl_hours`
* `load.model.tsb_hours`

Generated plans are expected to cite these signal IDs in structured fields and rationale so outputs stay auditable.

---

## 28-day plans

```bash
trailtraining --profile alice coach --prompt training-plan --plan-days 28
# or set TRAILTRAINING_PLAN_DAYS=28 in your .env to make it the default
```

The plan is split into phased training weeks (build → build → peak → recovery). Hard-day and rest-day constraints are enforced per rolling 7-day window across all weeks, not just single calendar weeks. `weekly_totals` reflects **week 1**, not the full 28-day sum, so ramp-rate validation remains meaningful.

---

## Soft evaluation with inter-rater reliability

```bash
# Single evaluation pass (default, parallel batches)
trailtraining --profile alice eval-coach --soft-eval

# Run 2 times and flag markers with high score variance
trailtraining --profile alice eval-coach --soft-eval --soft-eval-runs 2

# Fast mode: skip synthesis, just get scores
trailtraining --profile alice eval-coach --soft-eval --skip-synthesis

# Debug mode: sequential batches
trailtraining --profile alice eval-coach --soft-eval --no-parallel-batches
```

With `--soft-eval-runs N`, the evaluator runs N independent passes with temperature > 0. The report includes per-marker score variance; any marker with std > 0.5 on a 1–5 scale is printed as a warning. High variance means the rubric definition is ambiguous — it is useful for calibrating rubrics during development or before deploying a new prompt to production.

---

## Revision and automatic re-evaluation

```bash
# Revise and immediately check whether the revision helped
trailtraining --profile alice revise-plan --auto-reeval
```

`revise-plan` uses the original training plan plus its evaluation report to generate a revised candidate. It also writes comparison metadata so you can inspect whether the revised candidate or the original was preferred in pairwise judging.

With `--auto-reeval`, the revised plan is re-evaluated straight away against the deterministic constraint engine. A delta report is written to `revised-plan-reeval.json` with:

* `original_score`
* `revised_score`
* `delta_score`
* remaining violations
* grade / score metadata used by the current re-eval step

If the delta is negative the CLI prints a warning so you know to inspect the report before accepting the revision.

---

## Lifestyle constraints

```bash
# Via .env (recommended)
TRAILTRAINING_LIFESTYLE_NOTES="Weekdays: road runs or cycling only. One long mountain day on Saturday or Sunday."

# Or per-command override
trailtraining --profile alice coach --prompt training-plan \
  --lifestyle-notes "Weekdays: road only. Weekend mountain."
```

The `--lifestyle-notes` flag is available on `coach`, `eval-coach`, and `revise-plan`. The notes are recorded in the plan artifact at `meta.lifestyle_notes` and carried through the full pipeline. The soft evaluator uses them to avoid penalizing schedule-constrained choices — for example, it won't flag weekday road runs under `trail_specificity` or cycling sessions under `non_competing_focus` when those are forced by the athlete's schedule.

---

## Calendar export

```bash
trailtraining --profile alice plan-to-ics            # reads the most recent plan, opens Calendar.app
trailtraining --profile alice plan-to-ics --no-open  # write .ics only, skip Calendar.app
trailtraining --profile alice plan-to-ics --start-hour 6 --output ~/Desktop/plan.ics
```

`plan-to-ics` picks the most recently written plan, converts it to a standards-compliant `.ics` file, and on macOS opens it with Calendar.app so you can accept the import. After `revise-plan`, it exports `selected-plan.json` (the plan the pairwise judge preferred, which may be the original); a newer `coach_brief_training-plan.json` takes priority. Training sessions become timed events (default 07:00); rest days become all-day events.

Each event has a stable ID per profile and date, so re-importing a revised plan updates the existing events instead of adding duplicates. Pass `--timezone` (e.g. `America/New_York`) to pin events to a specific zone; otherwise they use your calendar's local time.

---

## Output layout

Readable results are copied to `~/TrailTraining/<profile>/Reports/`. The working files are in:

```
~/TrailTraining/<profile>/.data/prompting/
├── combined_rollups.json
├── formatted_personal_data.json
├── readiness_and_risk_forecast.json
├── coach_brief_training-plan.json / .txt
├── eval_report.json
├── eval_report.original.json          # when using the unified cycle
├── eval_report.revised.json           # when using the unified cycle
├── revised-plan.json / .txt
├── revised-plan-comparison.json
├── selected-plan.json / .txt
├── revised-plan-reeval.json           ← delta score (--auto-reeval only)
├── status_report.json                 ← `status`
├── nutrition_targets.json             ← `fuel`
├── today.json                         ← `today`
└── coach_brief_<recovery-status|meal-plan|session-review|race-fueling>.md
```

AI usage is logged to `~/TrailTraining/<profile>/.data/llm_usage.jsonl`.

---

## Soft evaluation rubrics

The soft evaluator grades plans across five rubrics. Markers are generated from your goal's sport profile and the goal itself:

| Rubric | Weight | What it checks |
|---|---|---|
| `goal_alignment` | 30% | Plan targets your goal and its sport (e.g. `trail_specificity`, `ride_specificity`, `discipline_balance`), not generic fitness |
| `plan_coherence` | 25% | Hard/easy spacing, session type matches purpose, totals arithmetic, week-level fatigue logic |
| `explanation_quality` | 20% | Reasoning is specific and non-generic, day purposes are useful |
| `caution_proportionality` | 15% | Warnings match context; missing data is acknowledged and acted on |
| `actionability` | 10% | Sessions are concrete enough to execute day-to-day and fit your time budget |

Each rubric is scored independently in its own LLM call (4 batch calls total, run in parallel by default). Rubric scores are derived from the average of their marker scores — they are never asked for directly, which prevents the model from anchoring a rubric score and then reverse-engineering marker evidence to match it.

Key markers include `week_coherence` (scored last within `plan_coherence`, after all per-session markers are filled), `weekly_totals_arithmetic` (checks that session durations match the stated weekly total), `missing_data_acknowledgment`, and `missing_data_behavioral_response` (checks that the plan actually adjusts conservatively when telemetry is absent, not just mentions it).

Two markers carry explicit **failure conditions** that trigger a score of 1 regardless of other evidence:

- `load_progression_logic` — planned week 1 volume is more than 15% above the last 7 days without explicit justification.
- `non_competing_focus` — sessions outside the goal's sports without a stated reason (the exact rule comes from the sport profile, e.g. more than one non-running session per week for a trail goal).

When `TRAILTRAINING_LIFESTYLE_NOTES` is set, the evaluator receives the constraints alongside the rubrics and adjusts scoring accordingly — road sessions forced by schedule constraints are not penalized under `trail_specificity`, and cycling sessions are not flagged under `non_competing_focus` when the schedule makes them the sensible weekday option.

---

## Development

```bash
pytest -q
mypy src/trailtraining
ruff check .
```

The hosted app's tests need its extra packages and an empty Postgres database, whose contents they delete. Without one they are skipped:

```bash
pip install -e ".[dev,analysis,web]"
TEST_DATABASE_URL=postgresql://user:password@localhost:5432/scratch pytest tests/hosted
```

`python -m tests.hosted.fake_services` starts stand-ins for Intervals.icu and the AI, to try the website without accounts or cost: set `INTERVALS_URL=http://127.0.0.1:8099`, `OPENROUTER_BASE_URL=http://127.0.0.1:8099/ai` and any `INTERVALS_CLIENT_ID` and `INTERVALS_CLIENT_SECRET`, then run `uvicorn --factory trailtraining.hosted.app:create_app`.

---

## Stack

Python 3.10–3.14 · Pydantic v2 · OpenAI SDK (OpenRouter) · pytest · ruff · mypy

Hosted app: FastAPI · Postgres (psycopg 3) · Docker · Google Cloud Run, Cloud SQL and Secret Manager

---

## Limitations

* The CLI requires user-managed credentials and local setup to run
* Effort scoring uses heart rate only (no power or pace models yet); activities without heart rate use per-sport defaults
* ATL / CTL / TSB are only as good as that underlying daily load signal
* Readiness/risk scoring still relies mainly on rolling-baseline heuristics rather than full Banister-style performance modeling
* Generation with structured JSON output requires OpenAI models via OpenRouter; non-OpenAI models lack reliable structured output support through the Responses API
* Revision quality still depends on the quality of both the first-pass plan and the evaluation report
* Not medical software — outputs should be reviewed with common sense

---

## License

MIT
