# Running the calling agent

[Quick start](../README.md#run-locally) · [Architecture](../ARCHITECTURE.md) · [API](#api-access) · [Troubleshooting](#troubleshooting)

## Choose an installation

Use Python 3.12 in an activated virtual environment. Run commands from the repository root.

| Installation | Command | Includes |
| --- | --- | --- |
| Web | `python -m pip install -r requirements-web.txt` | Browser console, API, local MiniLM search and evaluation |
| Full | `python -m pip install -r requirements.txt` | Web plus the LiveKit worker and optional sentence-transformers models |
| Development | `python -m pip install -r requirements-dev.txt` | Full installation plus pytest and Ruff |

Run `python app.py`. The web application defaults to `127.0.0.1:8001`. A fresh local checkout needs no `.env` for search or mock bookings. For optional services copy [the example](../.env.example) to `.env`, edit it privately and restart. Keep credentials out of Git, screenshots and browser code.

## Configure only the features you use

| Feature | Settings and behavior |
| --- | --- |
| Web voice and chat | Set `SARVAM_API_KEY`. The web agent can use Sarvam for both speech and answers. `LLM_PROVIDER` selects a preferred provider from `sarvam`, `openai` or `groq`. Other configured providers can serve as fallbacks. |
| Document search | The local defaults use `EMBEDDING_MODEL=all-MiniLM-L6-v2` and `RETRIEVAL_MODE=hybrid`. Set `QUERY_TYPO_REPAIR=false` to disable repair. `CONTEXTUAL_RETRIEVAL=false` skips model-written descriptions at upload. |
| Appointments | With `CAL_API_KEY` blank, the mock calendar offers hourly weekday slots from 09:00 through 18:00 in `Asia/Kolkata` by default. Set both `CAL_API_KEY` and `CAL_EVENT_TYPE_ID` only for real appointments. |
| Monitoring | `TRACING_ENABLED` controls local tracing. `TRACE_STORE_TEXT=false` omits question and answer text from local traces. Treat contact details in bookings, logs and exports as private. Enable external LangSmith tracing only if approved for your data. |
| Shared storage | `VOICE_DATABASE_URL` selects PostgreSQL for uploaded documents, bookings, calls, traces and evaluation records. Use a private TLS connection string. Tables initialize on first use. Existing local files stay separate. |

**Provider costs.** Speech, model answers, model-written upload context, generated questions, answer grading and phone traffic can incur charges. **Booking dialogs** and the default local **Retrieval** evaluation need no provider keys. **All** can include paid grading when a provider is configured.

## Manage documents

Use **Knowledge base** for pasted text, PDFs or a public URL. To add the sample clinic guide to a local index, stop the web process and run the following command.

```bash
python scripts/seed_kb.py --no-context sample_doc/clinic_faq.md
```

Restart the web process. In **Try a search**, check the source and full passage before investigating model output. Use **Compare without repair** to isolate spelling changes.

The seed and reindex scripts target local Chroma. Use the console for a PostgreSQL collection. If you change the local embedding model, stop writers, back up the index and run `python scripts/reindex_kb.py`. This replaces the collection using the stored passages. To change how documents are split, ingest the originals again.

## API access

[Interactive API documentation](http://127.0.0.1:8001/docs) is available in development. When configured, the admin token goes in **Settings** or an `X-Admin-Token` or `Authorization: Bearer` header.

| Access | Routes | Purpose |
| --- | --- | --- |
| Public | `GET /healthz`, `GET /health`, `GET /kb/info` | Liveness, component status and index information |
| Public | `WS /ws/voice`, `POST /query`, `POST /feedback` | Conversation with memory, one-off question and answer rating |
| Public | `GET /booking/slots?date=YYYY-MM-DD`, `POST /booking/intent` | Check times or submit a one-request booking command |
| Admin | `POST /ingest/text`, `/ingest/url`, `/ingest/pdf` | Add documents |
| Admin | `GET /kb/search?q=gold`, `GET /kb/sources`, `DELETE /kb/sources`, `DELETE /kb/clear` | Preview search or manage sources |
| Admin | `POST /booking/create`, `/booking/cancel`, `GET /booking/history`, `/booking/stats`, `/booking/list` | Direct appointment changes and records |
| Admin | `GET /calls`, `POST /calls/outbound` | Read the call log or request a real outbound call |
| Admin | `GET /ops/summary`, `/ops/timeseries`, `/ops/traces`, `/ops/traces/{trace_id}`, `/ops/export` | Inspect latency, estimated cost, retrieved passages and feedback |
| Admin | `GET /evaluation/datasets`, `POST /evaluation/generate`, `GET /evaluation/runs`, `POST /evaluation/runs`, `GET /evaluation/runs/{id}` | Manage test questions, launch suites and read saved results |

**Before exposing the server**, set `APP_ENV=production`, a random `ADMIN_API_TOKEN` of at least 24 characters and exact browser origins in `ALLOWED_ORIGINS`. Terminate TLS at the front end. Development without a token leaves management routes open. Public routes can consume provider credits, and a complete direct command to `/booking/intent` can create a booking immediately. Restrict those routes at the gateway if access should be private. Configure usage limits before enabling real providers.

### Optional Relay integration

The [Relay adapter](../voice_agent/server/routes/relay.py) is registered only when `RELAY_VOICE_TOKEN` is set. Both services need the same separate secret of at least 32 characters. Send it as a bearer token to `POST /relay/transcribe?language=hi-IN` with a raw `audio/webm` body of 1 to 1,000,000 bytes. Supported language codes are `en-IN`, `hi-IN` and `ta-IN`. This endpoint requires Sarvam and returns a `text` field. It has no booking, dialing or delivery actions.

## Containers and phone worker

[Docker Compose](../docker-compose.yml) reads `.env` and runs the web service in production mode. Set the admin token and allowed origins first. `docker compose up --build web` starts the web service on port 8001. Compose sets the database, search and evaluation paths under the `agent-data` volume at `/data`. Preserve this volume across restarts.

For phone service, the [LiveKit worker](../voice_agent/telephony/agent.py) runs as a separate long-lived process. It requires `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, Sarvam speech and either OpenAI or Groq. Use the same booking and knowledge storage as the web service.

- Inbound calls need a SIP trunk and a LiveKit dispatch rule for `voice-assistant`.
- Outbound calls need `OUTBOUND_TRUNK_ID`. [Trunk setup](../setup_vobiz_trunk.py) changes external provider configuration. The [dialing script](../make_vobiz_call.py) places real calls.
- Start a configured worker with `python telephony_vobiz.py start` or the Compose `telephony` profile. Restart a local worker after index changes.
- The Vercel web package uses [pyproject.toml](../pyproject.toml) and needs hosted storage for persistence. Run the phone worker separately. Use a WebSocket-capable host for continuous browser audio.

## Verify a change

With the development installation, run the following checks. The first retrieval run may download MiniLM.

```bash
ruff check .
python -m pytest
node --test tests/handsfree.mjs
python -m evaluation run --suite dialog --json results.json
python -m evaluation run --suite retrieval --html benchmark_report.html
```

The optional [browser tests](../tests/test_knowledge_console.py) use Playwright and Chromium. Install them with `python -m pip install playwright` and `python -m playwright install chromium`. The tests use a local FastAPI test client and a stubbed voice socket.

[CI](../.github/workflows/ci.yml) tests Python 3.11 and 3.12, then runs the sample retrieval and dialog checks. The [thresholds](../evaluation/thresholds.json) apply to the sample set. Evaluation on your own documents needs a reviewed question set. Generating questions from the console and running **Answers** both use a model.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| `/healthz` is OK but `/health` is degraded | Look at `api.status` and `knowledge_base.available`. A missing speech key disables the Playground. A failed model download affects local search. |
| The wrong time was proposed | Check the booking timezone and read the reply before confirmation. Reproduce the wording in a mock scenario. Check the actual calendar before retrying a live write. |
| Search returns an unrelated passage | Check the source, search wording and keyword coverage. Compare with repair disabled. A retrieved passage alone cannot establish a correct answer. |
| A saved run lacks a calendar snapshot | Older runs contain text only. Run **Booking dialogs** again to capture the calendar after each turn. |
| Results change after moving to PostgreSQL | Hosted search uses word-frequency cosine and BM25. Recheck the same questions against the hosted collection. |
| History disappears on restart | Check `BOOKINGS_DB_PATH`, volume mounts and `VOICE_DATABASE_URL`. Conversation sessions and rate limits live in process memory. Run one web process per local instance. |
