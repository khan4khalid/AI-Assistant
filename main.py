from flask import Flask, render_template, request, jsonify
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

app = Flask(__name__)

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = ChatGroq(
    api_key=api_key,
    model="llama-3.1-8b-instant"
)

@app.route("/")
def hello_world():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question")

    response = client.invoke([
        ("system", "Act like a helpful personal assistant"),
        ("human", question)
    ])

    answer = response.content

    return jsonify({"response": answer}), 200


@app.route("/summarize", methods=["POST"])
def summarize():

    email_text = request.form.get("email")

    prompt = f"""
    Summarize the following email in 2-3 sentences:

    {email_text}
    """

    response = client.invoke([
        ("system", "Act like an expert email assistant"),
        ("human", prompt)
    ])

    summary = response.content

    return jsonify({"response": summary}), 200


if __name__ == "__main__":
    app.run(debug=True)