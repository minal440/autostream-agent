import json

with open("knowledge.json") as f:
    kb = json.load(f)

def mock_lead_capture(name, email, platform):
    print(f"Lead captured successfully: {name}, {email}, {platform}")

def detect_intent(user):
    user = user.lower()

    if any(x in user for x in ["hi", "hello", "hey"]):
        return "greeting"
    
    elif any(x in user for x in ["buy", "subscribe", "i want", "sign up", "get started"]):
        return "high_intent"
    
    elif any(x in user for x in [
        "price", "pricing", "plan", "plans",
        "feature", "features",
        "refund", "support"
    ]):
        return "inquiry"
    
    return "unknown"

def answer_from_kb(query):
    query = query.lower()

    
    if any(x in query for x in ["price", "pricing", "plan", "plans", "feature", "features"]):
        basic = kb["pricing"]["basic"]
        pro = kb["pricing"]["pro"]

        return f"""
Basic Plan: {basic['price']}
- {basic['features'][0]}
- {basic['features'][1]}

Pro Plan: {pro['price']}
- {pro['features'][0]}
- {pro['features'][1]}
- {pro['features'][2]}
"""

    if "refund" in query:
        return kb["policies"]["refund"]

    if "support" in query:
        return kb["policies"]["support"]

    return "I couldn't find that info. Ask about pricing or features."

state = {
    "name": None,
    "email": None,
    "platform": None,
    "lead_stage": False
}

while True:
    user = input("You: ")

    if state["lead_stage"]:
        if not state["name"]:
            state["name"] = user
            print("Bot: What's your email?")
            continue
        
        elif not state["email"]:
            state["email"] = user
            print("Bot: Which platform do you use? (YouTube, Instagram, etc.)")
            continue
        
        elif not state["platform"]:
            state["platform"] = user

            mock_lead_capture(
                state["name"],
                state["email"],
                state["platform"]
            )

            print("Bot: Done! We'll contact you soon ")
            break

    intent = detect_intent(user)

    if intent == "greeting":
        print("Bot: Hello! I can help with pricing, features, or getting started ")

    elif intent == "high_intent":
        state["lead_stage"] = True
        print("Bot: Great! Let's get you started. What's your name?")

    elif intent == "inquiry":
        response = answer_from_kb(user)
        print("Bot:", response)

    else:
        print("Bot: I'm not sure I understood. Ask about pricing, features, or say 'I want to get started'.")
