import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import random
import tkinter as tk
from tkinter import scrolledtext

# Download NLTK data
nltk.download('punkt')
from nltk.tokenize import sent_tokenize

# Knowledge base file
kb_file = 'knowledge_base.txt'
if not os.path.exists(kb_file):
    with open(kb_file, 'w') as f:
        f.write("I am a chatbot created to assist you.\n")

# Load knowledge base
with open(kb_file, 'r') as file:
    kb_text = file.read()

sentences = sent_tokenize(kb_text)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(sentences)

# Context memory
context_memory = []

# Learning mode variables
learning_mode = False
pending_question = ""

# Greetings and small talk
greetings = ["hi", "hello", "hey", "good morning", "good evening"]
greet_responses = ["Hello!", "Hi there!", "Hey! How can I help you?"]
small_talk = {
    "how are you": ["I'm good, thanks!", "Doing great! How about you?", "I am fine, ready to chat!"],
    "what is your name": ["I'm your friendly chatbot!", "You can call me ChatBot.", "I don't have a real name, but I can chat!"]
}

# Preloaded FAQ
faq_questions = [
    "what is your name",
    "how are you",
    "what can you do",
    "where are you from",
    "who created you"
]
faq_answers = [
    "You can call me ChatBot.",
    "I'm doing great! How about you?",
    "I can chat with you and learn new answers.",
    "I exist in your computer!",
    "I was created by a friendly programmer."
]

fallback_responses = ["I’m not sure about that.", "Can you teach me the answer?", "I’ll need to learn that."]

# Chatbot response function
def chatbot_response(user_input):
    global sentences, X, context_memory, learning_mode, pending_question

    user_input_lower = user_input.lower()

    # Learning mode: store user's answer
    if learning_mode:
        answer = user_input.strip()
        if answer:
            sentences.append(answer)
            with open(kb_file, 'a') as file:
                file.write(answer + "\n")
            X = vectorizer.fit_transform(sentences)
            response = "Thanks! I've learned something new."
        else:
            response = random.choice(fallback_responses)
        learning_mode = False
        context_memory.append(pending_question)
        context_memory.append(response)
        return response

    # Greeting
    if any(greet in user_input_lower for greet in greetings):
        response = random.choice(greet_responses)
        context_memory.append(user_input)
        context_memory.append(response)
        return response

    # Small talk
    for key in small_talk:
        if key in user_input_lower:
            response = random.choice(small_talk[key])
            context_memory.append(user_input)
            context_memory.append(response)
            return response

    # FAQ
    for i, question in enumerate(faq_questions):
        if question in user_input_lower:
            response = faq_answers[i]
            context_memory.append(user_input)
            context_memory.append(response)
            return response

    # Context-aware Q&A
    combined_input = " ".join(context_memory[-3:] + [user_input])
    user_vec = vectorizer.transform([combined_input])
    similarity = cosine_similarity(user_vec, X)
    idx = np.argmax(similarity)
    score = similarity[0][idx]

    if score < 0.2:
        # Switch to learning mode
        learning_mode = True
        pending_question = user_input
        response = f"I don't know the answer to '{user_input}'. Please type the answer."
    else:
        response = sentences[idx]

    context_memory.append(user_input)
    context_memory.append(response)
    return response

# --- GUI Setup ---
root = tk.Tk()
root.title("ChatGPT Style Chatbot")
root.geometry("500x600")
root.configure(bg="#f7f7f8")

# Scrollable chat frame
chat_frame = tk.Frame(root, bg="#f7f7f8")
chat_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

canvas = tk.Canvas(chat_frame, bg="#f7f7f8")
scrollbar = tk.Scrollbar(chat_frame, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg="#f7f7f8")

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# User input
user_entry = tk.Entry(root, font=("Helvetica", 14))
user_entry.pack(fill=tk.X, padx=10, pady=(0,10))
user_entry.focus()

# Send button
def display_message(sender, message):
    # Bubble colors like ChatGPT style
    bubble_bg = "#e5e7eb" if sender=="You" else "#4ade80"
    text_color = "#000000" if sender=="You" else "#ffffff"
    align = "e" if sender=="You" else "w"

    bubble_frame = tk.Frame(scrollable_frame, bg="#f7f7f8")
    bubble_frame.pack(anchor=align, pady=5, padx=10)

    label = tk.Label(
        bubble_frame,
        text=message,
        bg=bubble_bg,
        fg=text_color,
        font=("Helvetica", 12),
        wraplength=400,
        justify="left",
        padx=10,
        pady=8,
        bd=0,
        relief="ridge"
    )
    label.pack()
    canvas.update_idletasks()
    canvas.yview_moveto(1)

def send_message(event=None):
    user_input = user_entry.get().strip()
    if user_input == "":
        return
    display_message("You", user_input)
    user_entry.delete(0, tk.END)
    if user_input.lower() == "exit":
        root.destroy()
        return
    response = chatbot_response(user_input)
    display_message("Bot", response)

send_button = tk.Button(root, text="Send", command=send_message, bg="#4ade80", fg="white", font=("Helvetica", 12), padx=10, pady=5)
send_button.pack(pady=(0,10))

user_entry.bind("<Return>", send_message)

# Initial bot message
display_message("Bot", "Hello! Ask me anything (type 'exit' to quit).")

root.mainloop()
