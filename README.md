# AI Calling Agent

**A voice assistant that answers questions from your documents and manages appointments.** Customers can speak or type in the browser, or call a connected phone number. Operators can check which passage the agent found and what happened to a booking.

[Run locally](#run-locally) · [Try a booking](#try-a-booking) · [Test search](#test-search) · [Results](#results) · [Architecture](ARCHITECTURE.md) · [Operations](docs/operations.md)

> **Kiran** asks for Monday at 2 PM. The agent checks the slot and reads back the details.
>
> **Kiran** says “No, 3 PM instead.”
>
> **What should the calendar show?** Nothing yet. The agent checks 3 PM, keeps Kiran’s details and asks again. Only after “Yes” does it save one appointment at 3 PM.

![Replay of turn four. Kiran requests 3 PM and the mock calendar is still empty.](docs/booking-replay.png)

## Run locally

Use Python 3.12 and a clean checkout. Leave provider keys and `VOICE_DATABASE_URL` unset for both examples. The first start downloads the MiniLM search model once, about 80 MB.

```bash
git clone https://github.com/broukrutha/Ai-Calling-Agent.git
cd Ai-Calling-Agent
git switch feature/voice-search-reliability  # Only needed while PR #6 is open
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python app.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Skip the branch switch once [PR #6](https://github.com/broukrutha/Ai-Calling-Agent/pull/6) is merged.

Open [the console](http://127.0.0.1:8001). [Health](http://127.0.0.1:8001/health) shows `degraded` when voice and chat have no key. The two examples below still work. Keep the local server private while admin access is open.

## Try a booking

1. Open [Evaluation](http://127.0.0.1:8001/#evaluation). Choose **Booking dialogs** and click **Run evaluation**.
2. In **Conversation replay**, select **Change 2 PM to 3 PM**. Click **Next turn** until turn 4. Check that the agent asks about 3 PM and the calendar says **No booking yet**.
3. Go to turn 5. Check for **one confirmed appointment at 3:00 PM**. Try **Previous turn** to see the earlier state again.

Each scenario runs the booking code against its own temporary calendar. The replay reads saved results. It cannot reserve a real slot, send an email or dial a number.

## Test search

1. Open [Knowledge base](http://127.0.0.1:8001/#knowledge) and select **Text**.
2. Name the source `Membership guide`. Paste `Gold membership includes parking.` and click **Add text**.
3. Search for `golddddd`. Choose **Compare without repair**. The original text stays in the search box.

![The repaired search for gold matches the keyword. The original spelling still finds the passage through similarity.](docs/search.png)

Both searches find the same passage here. Fixing the spelling raises keyword coverage from 0% to 100%. A strong word match alone cannot tell you whether the passage answers the question.

## What works with each setup

| To try | What you need |
| --- | --- |
| Search, booking replay, mock appointments and retrieval tests | The web installation above |
| Browser voice and chat in Playground | `SARVAM_API_KEY` for speech and the agent. Sarvam can also supply the language model. |
| Real appointments | `CAL_API_KEY` and `CAL_EVENT_TYPE_ID`. Leave the key blank for a mock calendar. |
| Phone calls | A separate LiveKit worker, SIP trunk, speech credentials and OpenAI or Groq |
| Shared hosted data | PostgreSQL through `VOICE_DATABASE_URL`. Hosted search uses a different ranking method. |

Provider-backed features can incur charges. See the [operator guide](docs/operations.md) for configuration and access controls. The [hosted console](https://broukrutha-voice-agent.vercel.app) may run an earlier version than this branch.

## Results

These are local regression tests on the [sample documents](sample_doc/) and [scripted conversations](evaluation/datasets/dialogs.json). They measure retrieval and booking behavior. Speech quality and live phone calls need separate tests.

| Check | Result |
| --- | ---: |
| Booking scenarios ended as expected | 15 / 15 |
| Answerable questions with all expected evidence retrieved | 83 / 83 |
| Answerable questions with a relevant passage ranked first | 77 / 83 (92.8%) |
| Questions with no answer that still returned a passage | 8 / 8 |

The last row is a limitation. A related passage can still lack the answer. The separate **Answers** suite checks whether the model declines those questions and requires a configured provider.

Run the two local checks in the activated environment. They use the bundled test data.

```bash
python -m evaluation run --suite dialog
python -m evaluation run --suite retrieval
```

[How a turn works](ARCHITECTURE.md) · [API and troubleshooting](docs/operations.md) · [Test thresholds](evaluation/thresholds.json)

Built by **R Broukrutha**, B.Tech student at Gokaraju Rangaraju Institute of Engineering & Technology (GRIET).
