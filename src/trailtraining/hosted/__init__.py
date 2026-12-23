"""The hosted web app: accounts, Intervals.icu sign-in, plans and chat, on FastAPI and Postgres.

The CLI is written for one person per process (settings in the environment, data in
files). Here every sync, plan and answer runs the same code in its own short-lived
process (`worker.py`) that sees one person's data and nothing else. Postgres holds the
rest. Start reading at `app.py`.
"""
