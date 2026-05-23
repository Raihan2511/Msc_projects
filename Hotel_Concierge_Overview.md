# IHCL Conversational Guest Experience Platform

## Proof of Concept — Feature Overview

---

## Executive Summary

The IHCL Conversational Guest Experience Platform is an AI-powered voice and text assistant designed for Indian Hotels Company Limited (IHCL). The system enables guests to discover hotels, explore room options, and get answers to service-related questions through natural conversation — via web or phone.

The platform uses a multi-agent architecture where specialized AI agents collaborate to handle different aspects of the guest journey, orchestrated in real time with voice-first interaction.

---

## System Architecture

```
Guest (Web / Phone)
        │
   Voice / Text Input
        │
        ▼
┌──────────────────────────────┐
│     Pipecat Voice Pipeline   │
│  STT → Agent System → TTS   │
└──────────┬───────────────────┘
           │
           ▼
┌──────────────────────────────┐
│   Multi-Agent Orchestrator   │
│                              │
│  ┌────────────────────────┐  │
│  │   Orchestrator Agent   │  │
│  │   (Intent & Routing)   │  │
│  └───┬──────────┬─────┬───┘  │
│      │          │     │      │
│      ▼          ▼     ▼      │
│  ┌──────┐  ┌──────┐ ┌────┐  │
│  │Search│  │ Room │ │FAQ │  │
│  │Agent │→ │Agent │ │Agent│  │
│  └──────┘  └──────┘ └────┘  │
│                              │
└──────────────────────────────┘
```

---

## Core Features

### 1. Voice-First Conversational Interface

- **Real-time speech recognition** with Azure Speech Services
  - Supports 8 English dialects (US, India, UK, Singapore, Australia, NZ, South Africa, Canada)
  - Auto language detection from speech input
  - Aggressive noise suppression and echo cancellation for real-world environments
- **Natural text-to-speech** with ElevenLabs (multilingual v2 model)
  - Configurable voice persona — warm, refined, unhurried tone
  - Real-time word-level streaming to frontend
- **Live transcription display** — both interim (as-you-speak) and final transcriptions sent to the frontend in real time

### 2. Intelligent Multi-Agent Routing

The system uses a **4-agent architecture** with automatic intent detection and routing:

| Agent            | Responsibility                                   | Trigger                                          |
| ---------------- | ------------------------------------------------ | ------------------------------------------------ |
| **Orchestrator** | Central routing, greetings, clarifications       | Every interaction starts here                    |
| **Search Agent** | Hotel discovery and browsing                     | "Hotels in Goa", "Taj properties near the beach" |
| **Room Agent**   | Room types and descriptions for a selected hotel | "Show me rooms", "Tell me about the suites"      |
| **FAQ Agent**    | Policies, services, loyalty programs             | "What's the check-in time?", "Pet policy?"       |

Agents hand off to each other seamlessly. For example:

> Guest: "I want a beachside hotel in Goa" → **Search Agent** finds hotels →
> Guest picks Taj Fort Aguada → **Room Agent** presents room options →
> Guest: "What's the cancellation policy?" → **FAQ Agent** answers → returns to flow

### 3. Hotel Search & Discovery (400+ IHCL Properties)

- Full-text search across **400+ hotels** from IHCL's Sanity CMS database
- Search by: **city, brand, amenities, occasion, or free-form natural language**
- Covers all IHCL brands: **Taj, Vivanta, SeleQtions, Ginger, ama Stays & Trails**
- Returns: hotel name, location, description, key highlights, and facilities
- Conversational presentation — results described naturally, not as lists

### 4. Room Browsing & Descriptions

- Fetches room types for any selected hotel from the database
- Presents: room name, size, bed configuration, capacity, amenities, and highlights
- Sensory, evocative descriptions designed for voice delivery
- Multi-turn: guests can ask follow-up questions about specific rooms
- Seamless handoff back to search if the guest wants a different hotel

### 5. FAQ & Knowledge Base

- **Weaviate vector database** with hotel FAQ entries
- Dual retrieval: **BM25 keyword search + semantic similarity search**
- Covers: check-in/out policies, cancellation, loyalty programs, amenities, accessibility, dining
- **Web search fallback** when the knowledge base doesn't have a confident answer
- Handles clarifying questions and follow-ups

### 6. Multi-Channel Support

| Channel            | Technology              | Status |
| ------------------ | ----------------------- | ------ |
| **Web**            | LiveKit WebRTC          | Live   |
| **Phone (Twilio)** | WebSocket + μ-law audio | Live   |
| **Text Chat**      | LiveKit data channel    | Live   |

- Web clients connect via LiveKit for real-time audio/video
- Phone callers connect via Twilio voice integration
- Text messages can be sent alongside voice for accessibility

---

## Guest Experience Flow

```
1. Guest connects (web or phone)
        │
2. Personalized greeting
   "Good morning! Welcome to IHCL. I am Viraj, your personal
    guest experience specialist..."
        │
3. Guest states intent
   "I'm looking for a luxury hotel in Rajasthan"
        │
4. Orchestrator routes to Search Agent
        │
5. Search Agent presents matching hotels
   "I found some wonderful options for you in Rajasthan.
    The Rambagh Palace in Jaipur is a former royal residence..."
        │
6. Guest selects a hotel → Room Agent activated
   "The Rambagh Palace offers several room categories.
    The Royal Suite features hand-painted frescoes..."
        │
7. Guest asks a question → FAQ Agent handles
   "Check-in is from 2 PM, and early check-in can be arranged
    based on availability..."
        │
8. Conversation continues naturally across agents
```

---

## AI Persona: Viraj

The system operates as **Viraj**, an elite IHCL guest experience specialist. Key persona traits:

- **Warm and refined** — creates a sense of luxury from the first interaction
- **Knowledgeable** — deep expertise across all IHCL brands and properties
- **Conversational** — speaks naturally, avoids bullet points or technical language
- **Culturally aware** — understands Indian hospitality traditions and guest expectations
- **Proactive** — anticipates needs and offers relevant suggestions

---

## Technical Stack

| Component           | Technology                             |
| ------------------- | -------------------------------------- |
| **Voice Pipeline**  | Pipecat (open-source voice framework)  |
| **Speech-to-Text**  | Azure Speech Services                  |
| **Text-to-Speech**  | ElevenLabs Multilingual v2             |
| **LLM**             | Azure OpenAI (GPT-4 class)             |
| **Agent Framework** | LangGraph (multi-agent orchestration)  |
| **Vector Database** | Weaviate (FAQ search)                  |
| **Hotel Data**      | Sanity CMS (400+ hotels, 50MB dataset) |
| **Real-time Comms** | LiveKit (WebRTC)                       |
| **Telephony**       | Twilio Voice                           |
| **Backend API**     | FastAPI (Python)                       |
| **Session Store**   | Redis                                  |
| **Database**        | PostgreSQL                             |
| **Observability**   | Langfuse (LLM tracing)                 |
| **Deployment**      | Docker Compose                         |

---

## Real-Time Frontend Features

- **Live transcription** — user speech appears on screen as they speak
- **Agent status indicators** — "Processing..." displayed during agent tool calls
- **Word-by-word agent speech** — bot's response streams to the frontend as it speaks
- **User interruption support** — guest can interrupt the bot mid-speech
- **Idle detection** — progressive prompts after 5 minutes of silence, then graceful disconnect

---

## Data Coverage

- **400+ IHCL hotels** across India and international locations
- **All 5 IHCL brands**: Taj, Vivanta, SeleQtions, Ginger, ama Stays & Trails
- Per hotel: name, city, state, description, facilities, dining venues, highlights, images
- Per room: name, type, size, bed configuration, capacity, amenities, highlights, images
- FAQ entries covering standard hospitality policies and services

---

## Key Differentiators

1. **Voice-first design** — built for natural spoken conversation, not chat widgets
2. **Multi-agent specialization** — each agent is an expert in its domain, not a single monolithic bot
3. **Seamless agent transitions** — guests don't notice when control passes between agents
4. **Real-time transcription** — full transparency of what the system heard and is saying
5. **Multi-channel** — same AI experience whether the guest is on web or phone
6. **Scalable architecture** — new agents (booking, concierge, loyalty) can be added without changing existing ones
7. **Production-grade voice quality** — noise suppression, echo cancellation, multi-dialect support

---

## Future Roadmap

| Phase       | Feature              | Description                                                 |
| ----------- | -------------------- | ----------------------------------------------------------- |
| **Next**    | Booking Agent        | End-to-end room reservation with date selection and payment |
| **Next**    | Offers & Pricing     | Real-time rate display and promotional packages             |
| **Planned** | Concierge Agent      | Restaurant reservations, transportation, local experiences  |
| **Planned** | Loyalty Integration  | IHCL membership recognition, points redemption              |
| **Planned** | Multi-language Voice | Hindi, Tamil, and other regional language TTS/STT           |
| **Planned** | Post-Stay Feedback   | Automated follow-up and satisfaction surveys                |

---

_Prepared by Rezolve for IHCL_
_February 2026_
