from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline, set_seed
import uuid
import time

app = Flask(__name__)
CORS(app)

# Session storage for memory (in production, use Redis/DB)
sessions = {}

# Load BETTER model - GPT-2 Medium (345M params)
# If too large for Render free tier, use "gpt2" instead
try:
    print("Loading GPT-2 Medium model...")
    chatbot = pipeline(
        "text-generation",
        model="gpt2-medium",
        device=-1  # CPU (use 0 for GPU if available)
    )
    print("Model loaded!")
except:
    print("Falling back to base GPT-2")
    chatbot = pipeline("text-generation", model="gpt2")

set_seed(int(time.time()))

def get_session(session_id):
    """Get or create a session"""
    if session_id not in sessions:
        sessions[session_id] = {
            "messages": [],
            "created": time.time()
        }
    return sessions[session_id]

def clean_messages(messages, max_history=5):
    """Keep only recent messages"""
    return messages[-max_history:] if len(messages) > max_history else messages

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json
        user_msg = data.get("message", "").strip()
        session_id = data.get("session_id", str(uuid.uuid4()))
        
        if not user_msg:
            return jsonify({
                "reply": "Please send a message.",
                "session_id": session_id
            })
        
        session = get_session(session_id)
        
        # Add user message to history
        session["messages"].append(f"You: {user_msg}")
        
        # Build prompt with memory
        if len(session["messages"]) > 1:
            # Use last 4 exchanges as context
            context = "\n".join(session["messages"][-8:])  # Last 4 exchanges
            prompt = f"{context}\nAI:"
        else:
            prompt = f"You: {user_msg}\nAI:"
        
        # Generate response
        response = chatbot(
            prompt,
            max_length=150,
            num_return_sequences=1,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True
        )[0]["generated_text"]
        
        # Extract AI's reply
        lines = response.split("\n")
        ai_reply = ""
        for line in lines:
            if line.startswith("AI:"):
                ai_reply = line[3:].strip()
                break
        
        # If no AI: tag found, take last line
        if not ai_reply:
            ai_reply = lines[-1].replace("You:", "").replace("AI:", "").strip()
        
        # Clean up
        ai_reply = ai_reply.split("You:")[0].split("\n")[0].strip()
        
        # Add AI response to memory
        session["messages"].append(f"AI: {ai_reply}")
        
        # Clean old messages
        session["messages"] = clean_messages(session["messages"], max_history=10)
        
        return jsonify({
            "reply": ai_reply,
            "session_id": session_id,
            "memory_length": len(session["messages"])
        })
        
    except Exception as e:
        return jsonify({
            "reply": f"AI Error: {str(e)}",
            "session_id": session_id if 'session_id' in locals() else "error"
        })

@app.route("/clear_memory", methods=["POST"])
def clear_memory():
    """Clear session memory"""
    data = request.json
    session_id = data.get("session_id")
    if session_id in sessions:
        sessions[session_id]["messages"] = []
    return jsonify({"status": "memory cleared"})

@app.route("/")
def home():
    return "AI Chatbot Pro Backend with Memory"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)