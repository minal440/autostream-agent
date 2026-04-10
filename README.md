# AutoStream Conversational AI Agent

##  Project Overview

This project implements a Conversational AI Agent for a fictional SaaS product **AutoStream**, which provides automated video editing tools for content creators.

The agent is designed to:

* Understand user intent
* Answer queries using a knowledge base (RAG)
* Identify high-intent users
* Capture leads via a tool-based workflow

---

## Features

### 1. Intent Detection

The agent classifies user input into:

* Greeting
* Product/price inquiry
* High-intent (ready to sign up)

### 2. RAG (Retrieval-Augmented Generation)

The agent retrieves answers from a local JSON knowledge base containing:

* Pricing details
* Features
* Company policies

### 3. Lead Capture Tool

When high intent is detected, the agent:

* Collects Name, Email, Platform
* Calls a mock API function:

```python
def mock_lead_capture(name, email, platform):
    print(f"Lead captured successfully: {name}, {email}, {platform}")
```

---

## Conversation Flow

1. User asks about pricing
2. Agent retrieves information from knowledge base
3. User shows intent to buy
4. Agent collects lead details
5. Tool is executed

---

## Tech Stack

* Python 3.9+
* Basic RAG using JSON
* State management using Python dictionary
* CLI-based conversational interface

---

## How to Run

1. Clone the repository:

```
git clone <your-repo-link>
cd autostream-agent
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the app:

```
python app.py
```

---

## Architecture Explanation

This project uses a modular architecture separating intent detection, retrieval, and action execution. A lightweight state management system using a Python dictionary maintains conversation context across multiple turns, enabling a guided lead capture flow.

The RAG system is implemented using a structured JSON knowledge base, ensuring accurate and deterministic responses instead of relying on hallucinated outputs. This approach keeps responses grounded in predefined business data.

The lead capture process is designed as a gated workflow, ensuring that the API function is only triggered after collecting all required user details (name, email, platform). This prevents premature execution and mimics real-world SaaS onboarding pipelines.

---

## WhatsApp Integration (Approach)

This agent can be integrated with WhatsApp using services like Twilio.

* Incoming messages are received via webhooks
* The backend processes the message using the agent logic
* Responses are sent back via Twilio API
* Session state can be stored in Redis or a database for persistence

---

## Future Improvements

* Replace keyword intent detection with LLM-based classification
* Use vector databases (FAISS) for advanced RAG
* Deploy as an API using FastAPI
* Integrate with real CRM systems

---
