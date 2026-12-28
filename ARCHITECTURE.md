# How the agent handles a call

[Run locally](README.md#run-locally) · [Replay the example](README.md#try-a-booking) · [Code map](#code-map) · [Operations](docs/operations.md)

Kiran asks for Monday at 2 PM, then says **“No, 3 PM instead.”** Should the calendar change? The agent has a new time to check and still needs Kiran’s approval. The calendar stays empty until Kiran confirms 3 PM.

## Two ways into the system

The browser talks to a FastAPI server. Phone audio goes to a separate LiveKit worker through a SIP trunk, the connection between the telephone network and the worker. Both paths use the same document search and calendar code. Each handles its own conversation.

```mermaid
flowchart TD
    Web["Browser console"] -->|"/ws/voice"| API["FastAPI · web conversation"]
    Phone["Phone call"] -->|"SIP trunk"| Worker["LiveKit worker"]
    API -->|"Appointment"| Dialog["Booking dialog"]
    API -->|"Question"| Search["Document search"]
    Worker -->|"Search tool"| Search
    Worker -->|"Appointment"| Approval["Phone confirmation"]
    Dialog --> Calendar["Calendar adapter"]
    Approval --> Calendar
    Search --> KB[("Chroma or PostgreSQL")]
    Calendar -->|"Configured"| Cal["Cal.com"]
    Calendar --> Records[("SQLite or PostgreSQL")]
```

The console also uses HTTP for administration, search previews and evaluations. The diagram follows the conversation paths. In mock mode the adapter uses only the booking database.

## Follow one booking

The web dialog keeps the proposed time, name and email in the current session. It asks for missing details one at a time. The language model does not choose when to save an appointment.

```mermaid
sequenceDiagram
    actor K as Kiran
    participant D as Booking dialog
    participant C as Calendar
    K->>D: Book next Monday at 2 PM
    D->>C: Check Monday
    C-->>D: 2 PM available
    D-->>K: May I have your name?
    K->>D: Kiran
    D-->>K: What email should I use?
    K->>D: kiran@example.org
    D-->>K: Shall I book 2 PM?
    K->>D: No, 3 PM instead
    D->>C: Check Monday again
    C-->>D: 3 PM available
    D-->>K: Shall I book 3 PM?
    Note over D,C: No appointment saved yet
    K->>D: Yes
    D->>C: Create one booking at 3 PM
    C-->>D: Confirmed with reference
    D-->>K: Read back the time and reference
```

| What the caller does | What the agent does |
| --- | --- |
| Offers one clear replacement time | Keeps the date and contact details, checks availability and reads the new proposal back. |
| Declines without a replacement | Ends the proposal. A time inside “No, don’t book at 3 PM” gives no consent. |
| Confirms after another caller took the slot | Handles the conflict and asks for a different time. |
| Asks to cancel | Looks up the booking by reference and asks for confirmation before cancellation. |

**The entry point matters.** The phone worker keeps a pending action per call. The next caller turn must confirm it, and the tool must repeat the same details. Changing the time requires a new proposal. The one-request HTTP endpoint `POST /booking/intent` works differently. A complete direct command with a name, email and available slot can book immediately. Admin create and cancel actions also write directly.

**How to verify it.** The [dialog evaluator](evaluation/dialog_eval.py) plays the [same five turns](evaluation/datasets/dialogs.json) through the web booking code. After every reply it reads the temporary database. The test checks for four empty snapshots and one confirmed 3 PM appointment on turn five. The [replay](static/js/dialog-replay.js) displays those snapshots without rerunning the conversation.

## Follow one question

Suppose the membership guide says **“Gold membership includes parking.”** A caller asks, “Does golddddd include parking?” The agent uses retrieval-augmented generation (RAG). It finds relevant passages first and gives them to the model as reference material.

1. **Index the document.** Extract the text, split it into passages along headings and keep the source, section and page when available. With a configured model, each passage can also get a short search description at upload time. Citations show the source text.
2. **Prepare the question.** Join spelled letters such as `G O L D`. Hybrid search can repair repeated letters and adjacent swaps when exactly one candidate matches the indexed vocabulary. Ambiguous words stay unchanged. The caller’s original text stays visible.
3. **Find candidates.** BM25 ranks passages by their words, giving rare terms more weight. Local MiniLM embeddings represent meaning as vectors so differently worded questions can match. For a follow-up such as “What about parking?”, search can also include the previous topic at a lower weight.
4. **Rank and filter.** Combine similarity with a bonus for keyword coverage. Drop weak matches and those far behind the best score. The default is up to three passages for a narrow question. Broad questions can use more.
5. **Answer with evidence.** The web agent sends numbered passages to the model with instructions to acknowledge missing information. The console can show citations while speech stays brief. Search preview stops after ranking, so it works without a model key.

The local scoring formula is `similarity + 0.2 × keyword_coverage²` at the default settings. With the same passage, a complete keyword match adds 0.2. No keyword match adds zero. These scores describe relevance. A model can still answer incorrectly, so [retrieval and generated answers are tested separately](README.md#results).

## Where state lives

| State | Local installation | With `VOICE_DATABASE_URL` |
| --- | --- | --- |
| Documents and search | Chroma on disk, MiniLM vector similarity and BM25 | PostgreSQL, word-frequency cosine similarity and BM25. The serialized collection is limited to 10 MB. |
| Bookings, call log, traces and saved evaluations | SQLite | PostgreSQL |
| Conversation history and pending actions | In memory for the connection or call | Same. Reconnecting starts a new conversation. |
| Scripted booking scenarios | A temporary SQLite database per scenario | Same. Each scenario forces the mock calendar. |

The hosted search path is designed for small collections and does not run MiniLM. Measure it separately before comparing its results with the local benchmark.

## Voice and interruptions

The browser sends microphone audio over a WebSocket. Speech recognition produces text. The web agent routes an active booking to the dialog first. For a question, the agent can reuse a cached answer keyed by question, language, prompt version and index revision. Follow-ups bypass this shared lookup.

As the model responds, the speech pipeline groups text into clauses and sentences for synthesis. The browser can play early audio while the rest is being generated. A cancel message stops the current response. Cancelling playback does not undo a saved appointment.

## Code map

| Start here | For |
| --- | --- |
| [Server](voice_agent/server/app.py) · [WebSocket](voice_agent/server/routes/voice_ws.py) · [Pipeline](voice_agent/pipeline.py) | Requests, session lifetime, speech and routing |
| [Dialog](voice_agent/booking/dialog.py) · [Language rules](voice_agent/booking/nlu.py) · [Calendar](voice_agent/booking/calcom.py) | What counts as confirmation and how writes happen |
| [Document processing](voice_agent/document_processor.py) · [Chunking](voice_agent/chunking.py) · [Search](voice_agent/rag_pipeline.py) | How source text becomes evidence |
| [Spelling repair](voice_agent/query_repair.py) · [BM25](voice_agent/lexical.py) · [Hosted search](voice_agent/hosted_search.py) | Why two spellings rank differently |
| [Phone worker](voice_agent/telephony/agent.py) · [Phone tools](voice_agent/telephony/tools.py) | What the phone agent can request |
| [Booking tests](tests/test_booking_dialog.py) · [Evaluation runner](evaluation/runner.py) · [Thresholds](evaluation/thresholds.json) | How to reproduce a failure and check a fix |
