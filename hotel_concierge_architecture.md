# Hotel Concierge — Full System Architecture

## Overview

A voice-first hotel booking assistant built on Pipecat (real-time audio pipeline) + LangGraph (multi-agent orchestration) + a custom fine-tuned **Qwen 2.5 7B** model served on RunPod via vLLM.

---

## High-Level Flow

```mermaid
graph TD
    User["👤 User (Voice / Text)"]
    LK["LiveKit Room"]
    Pipecat["🎙️ Pipecat Pipeline\n(agent/main.py)"]
    STT["Azure STT\nAzureSTTWithNoiseSuppression"]
    TTS["ElevenLabs TTS\n(Voice: Viraj)"]
    LG["🧠 LangGraph Processor\n(langgraph.py)"]
    Coord["🗂️ Coordinator\n(coordinator.py)"]

    User -->|audio stream| LK
    LK --> Pipecat
    Pipecat --> STT
    STT -->|transcription| LG
    LG --> Coord
    Coord -->|spoken text| TTS
    TTS --> LK
    LK --> User
```

---

## Layer 1 — Entry Point & Transport

| File | Role |
|---|---|
| `agent/main.py` | FastAPI app. `/start` endpoint creates a bot session, `/ws` handles Twilio WebSocket calls |
| `src/bot/infrastructure/transport.py` | Creates LiveKit or Twilio transport depending on `source` (web / call) |
| `src/bot/infrastructure/events.py` | LiveKit event hooks — `on_first_participant_joined` fires greeting TTS, `on_data_received` handles RTVI text messages |

---

## Layer 2 — Pipecat Real-Time Pipeline

```mermaid
graph LR
    Transport["LiveKit Transport\n(mic input)"]
    STT["Azure STT"]
    LGProc["UnifiedLanggraphProcessor\n(processors/langgraph.py)"]
    TTS["ElevenLabs TTS"]
    Out["LiveKit Transport\n(speaker output)"]

    Transport --> STT --> LGProc --> TTS --> Out
```

- **`processors/langgraph.py`** — Bridges Pipecat frames to LangGraph. Receives `TranscriptionFrame`, invokes the multi-agent graph, streams text chunks back to TTS.

---

## Layer 3 — LangGraph Multi-Agent System

### Coordinator (`core/coordinator.py`)

The brain of the routing. Manages which agent handles each turn.

```mermaid
graph TD
    Handle["handle_message\n(runs current agent)"]
    CheckRoute["check_routing\n(reads last message)"]
    
    Handle --> CheckRoute

    CheckRoute -->|"route_to_search_agent"| RS["route_to_search node"]
    CheckRoute -->|"route_to_room_agent"| RR["route_to_room node"]
    CheckRoute -->|"route_to_faq_agent"| RF["route_to_faq node"]
    CheckRoute -->|"handoff_to_room"| RR
    CheckRoute -->|"handoff_to_search"| RSH["route_to_search_from_handoff"]
    CheckRoute -->|"back_to_orchestrator"| BTO["back_to_orchestrator node"]
    CheckRoute -->|"end"| END["__end__"]

    RS --> Handle
    RR --> Handle
    RF --> Handle
    RSH --> Handle
    BTO --> Handle
```

---

### The 4 Agents

#### 1. Orchestrator (`agents/orchestrator.py`)
- **Model:** Qwen 2.5 7B via `VLLM_BASE_URL`
- **Tools bound:** `route_to_search_agent`, `route_to_room_agent`, `route_to_faq_agent`
- **Job:** Classify user intent and dispatch to the correct specialist agent
- **Safety net:** If model fails to call a tool, keyword matching force-injects the correct route:
  - "looks interesting", "book", "I want" → `route_to_room_agent`
  - "hotels", "find", "Goa", "Taj" → `route_to_search_agent`
- **Prompt:** `config/orchestrator_prompt.py`

#### 2. Search Agent (`agents/search.py`)
- **Model:** Qwen 2.5 7B via `VLLM_BASE_URL`
- **Tools bound:** `search_taj_hotels`, `handoff_to_room_agent`, `handoff_to_orchestrator`
- **Job:** Search for hotels, present results, detect if user picks one → auto-handoff to room agent
- **Key logic:** `post_search_handler` — if user query matches a hotel name in results, auto-generates `handoff_to_room_agent` without the model needing to decide
- **Prompt:** `config/search_prompt.py`

#### 3. Room Agent (`agents/room.py`)
- **Model:** Qwen 2.5 7B via `VLLM_BASE_URL`
- **Tools bound:** `get_hotel_rooms`, `handoff_to_search_agent`, `handoff_to_orchestrator`
- **Job:** Fetch room types for a specific hotel, describe rooms, guide toward booking
- **Prompt:** `config/room_prompt.py`

#### 4. FAQ Agent (`agents/faq.py`)
- **Model:** Qwen 2.5 7B via `VLLM_BASE_URL`
- **Tools bound:** `get_faq_answer`, `handoff_to_orchestrator`
- **Job:** Answer policy questions (check-in, cancellation, loyalty programs) using a knowledge base
- **Forced first call:** Always calls `get_faq_answer` on first turn — never answers from model memory
- **Prompt:** `config/faq.py`

---

### Agent Handoff Map

```mermaid
graph LR
    Orch["Orchestrator"]
    Search["Search Agent"]
    Room["Room Agent"]
    FAQ["FAQ Agent"]

    Orch -->|"route_to_search_agent"| Search
    Orch -->|"route_to_room_agent"| Room
    Orch -->|"route_to_faq_agent"| FAQ

    Search -->|"handoff_to_room_agent\n(user picks hotel)"| Room
    Search -->|"handoff_to_orchestrator"| Orch

    Room -->|"handoff_to_search_agent\n(user wants new search)"| Search
    Room -->|"handoff_to_orchestrator"| Orch

    FAQ -->|"handoff_to_orchestrator"| Orch
```

---

## Layer 4 — The Fine-Tuned Model (`src/bot/models/vllm_chat.py`)

This is the most important custom component. It is a **drop-in replacement for `ChatOpenAI`** called `VLLMChatModel`.

### Why it exists
Standard `ChatOpenAI` expects the API to return structured `tool_calls` in the JSON response. Our fine-tuned Qwen model outputs raw JSON text like:
```json
{"tool_calls": [{"name": "search_taj_hotels", "arguments": {"query": "hotels in Goa"}}]}
```

vLLM returns this as plain string content — `message.tool_calls` stays empty → LangGraph sees no tool calls → agents break.

### What it does
```mermaid
graph LR
    A["Messages in"] --> B["Call vLLM via ChatOpenAI"]
    B --> C{"tool_calls in\nresponse?"}
    C -->|"Already structured"| D["Use as-is"]
    C -->|"Plain text JSON"| E["_parse_tool_calls()"]
    E --> F["Build ToolCall objects"]
    F --> G["AIMessage with tool_calls populated"]
    C -->|"Plain text"| H["Pass through unchanged\n(conversational response)"]
```

### Key config (from `.env`)
```
VLLM_BASE_URL=https://jackie-instantly-musician-styles.trycloudflare.com/v1
VLLM_MODEL_NAME=qwen-tools
```

---

## Layer 5 — Tools

| Tool File | Tools | What They Do |
|---|---|---|
| `tools/search_tools.py` | `search_taj_hotels` | Calls API backend (`GET /hotels`), caches results in Redis, pushes hotel cards to frontend via LiveKit DataChannel |
| `tools/search_tools.py` | `get_hotel_rooms` | Calls API backend (`GET /hotels/{id}/rooms`), pushes room cards to frontend |
| `tools/faq.py` | `get_faq_answer` | Queries Weaviate vector store for FAQ answers |
| `tools/communication.py` | `route_to_*`, `handoff_to_*` | Routing signals — return empty string, coordinator reads the tool call name |
| `tools/taj_data_loader.py` | (internal) | Loads hotel data from Sanity CMS, caches in Redis under `hotel_concierge:hotels` |

---

## Layer 6 — API Backend (`api/`)

FastAPI service running on **port 8000**.

| Route | Method | Purpose |
|---|---|---|
| `/hotels` | GET | Search hotels from Redis cache (populated by Sanity CMS loader) |
| `/hotels/{id}/rooms` | GET | Get room types for a specific hotel |
| `/hotel-data` | GET | Raw dump of Redis hotel cache |
| `/refresh-hotel-data` | POST | Clear Redis cache, force re-fetch from Sanity |
| `/livekit/room` | POST | LiveKit room management |
| `/health` | GET | Health check |

---

## Layer 7 — Data & Caching

```mermaid
graph LR
    Sanity["Sanity CMS\n(hotel data source)"]
    Loader["taj_data_loader.py"]
    Redis["Redis\n:6379"]
    API["API Backend"]
    Agent["Agent Tools"]

    Sanity -->|"REST API"| Loader
    Loader -->|"hotel_concierge:hotels"| Redis
    Loader -->|"hotel_concierge:rooms"| Redis
    Redis --> API
    Redis --> Agent
```

**Redis key naming:**
- `hotel_concierge:hotels` — global hotel catalog
- `hotel_concierge:rooms` — rooms by hotel ID
- `hotel_concierge:hotels:{room_id}:{uuid}` — per-session search results
- `geo_cache:{query}` — geocoding cache (30 days TTL)

---

## Layer 8 — Infrastructure (Docker)

```
docker-compose.yml
├── redis        → port 6379   (hotel data cache, session store)
├── api          → port 8000   (hotel search, rooms API)
└── agent        → port 8001   (Pipecat + LangGraph bot)
```

All three share the `.env` file. Agent depends on Redis being healthy. API depends on Redis being healthy.

---

## Complete Request Lifecycle Example

> User says: **"Show me hotels in Goa"** → **"Taj Holiday looks interesting"** → **"What's the check-in time?"**

```mermaid
sequenceDiagram
    participant U as User
    participant P as Pipecat
    participant O as Orchestrator
    participant S as Search Agent
    participant R as Room Agent
    participant F as FAQ Agent
    participant API as API :8000
    participant Redis

    U->>P: "Show me hotels in Goa"
    P->>O: transcription
    O->>S: route_to_search_agent
    S->>API: GET /hotels?city=Goa
    API->>Redis: fetch hotel_concierge:hotels
    Redis-->>API: hotel list
    API-->>S: 5 hotels
    S-->>P: "Found 5 hotels! Check your screen."
    P-->>U: TTS spoken response

    U->>P: "Taj Holiday looks interesting"
    P->>O: transcription
    O->>R: route_to_room_agent (TOOL 2 - new!)
    R->>API: GET /hotels/{id}/rooms
    API-->>R: room types
    R-->>P: "Here are the rooms for Taj Holiday Village!"
    P-->>U: TTS spoken response

    U->>P: "What's the check-in time?"
    P->>O: transcription
    O->>F: route_to_faq_agent
    F->>F: get_faq_answer("check-in time")
    F-->>P: "Check-in is from 2 PM onwards."
    P-->>U: TTS spoken response
```
