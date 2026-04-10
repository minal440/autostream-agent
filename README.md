# AutoStream Conversational AI Agent

## Repository Link

https://github.com/minal440/autostream-agent

## Project Overview

This project implements a **Conversational AI Agent** for a fictional SaaS product **AutoStream**, which provides automated video editing tools for content creators.

The agent is designed to:

* Understand user intent
* Answer queries using a knowledge base (RAG)
* Identify high-intent users
* Capture leads via a tool-based workflow

## Features

### 1. Intent Detection

The agent classifies user input into:

* Greeting
* Product/price inquiry
* High-intent (ready to sign up)

A rule-based approach is used for reliability, with support for future LLM-based upgrades.

### 2. RAG (Retrieval-Augmented Generation)

The agent retrieves answers from a local JSON knowledge base containing:

* Pricing details
* Features
* Company policies

This ensures responses are accurate, consistent, and grounded in predefined data.

### 3. Lead Capture Tool

When high intent is detected, the agent:

* Collects:

  * Name
  * Email
  * Creator Platform (YouTube, Instagram, etc.)
* Calls a mock API function **only after all details are collected**

```python
def mock_lead_capture(name, email, platform):
    print(f"Lead captured successfully: {name}, {email}, {platform}")
```
## Conversation Flow

1. User initiates conversation
2. Agent identifies intent
3. Agent retrieves relevant information (RAG)
4. User expresses high intent
5. Agent collects lead details step-by-step
6. Lead capture function is executed

## Tech Stack

* Python 3.9+
* JSON-based knowledge base (RAG)
* Rule-based intent detection
* Stateful conversation management (Python dictionary)
* CLI-based interface

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/minal440/autostream-agent
cd autostream-agent
```
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python app.py
```

---

## Architecture Explanation

The system is designed using a modular architecture that separates intent detection, retrieval, and action execution.

A lightweight state management system (Python dictionary) is used to maintain context across multiple conversation turns, enabling a smooth and guided lead capture experience.

The RAG pipeline is implemented using a structured JSON knowledge base, ensuring deterministic and accurate responses instead of relying on generative outputs. This improves reliability and avoids hallucination.

The lead capture process is implemented as a gated workflow, where user details (name, email, platform) are collected sequentially. The tool (API function) is triggered only after all required inputs are received, preventing premature execution.

The architecture is designed to be easily extendable to LLM-based intent detection and vector database-based retrieval.

## WhatsApp Integration (Approach)

This agent can be integrated with WhatsApp using **Twilio APIs**.

* Incoming messages are received via webhooks
* Backend processes messages using agent logic
* Responses are sent back via Twilio API
* Session state can be stored using Redis or a database for multi-turn conversations

## Future Improvements

* Integrate LLM-based intent classification (e.g., GPT models)
* Use vector databases (FAISS) for semantic search
* Build API layer using FastAPI
* Add web UI (Streamlit)
* Integrate with CRM systems for real lead management



---
