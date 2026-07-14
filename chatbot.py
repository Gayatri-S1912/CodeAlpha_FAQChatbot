import tkinter as tk
from tkinter import scrolledtext
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string
nltk.download('punkt')

# Send Button Function
def send_message():
    user_message = entry.get().strip()

    if user_message == "":
        return

    processed_message = preprocess(user_message)

    chat_area.config(state="normal")
    chat_area.insert(tk.END, "You: " + user_message + "\n")

    questions = list(faq.keys())
    processed_questions = [preprocess(q) for q in questions]

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(processed_questions + [processed_message])

    similarity = cosine_similarity(vectors[-1], vectors[:-1])

    best_match = similarity.argmax()

    if similarity[0][best_match] > 0.15:
        answer = faq[questions[best_match]]
    else:
        answer = "Sorry! I couldn't understand your question."

    chat_area.insert(tk.END, "Bot: " + answer + "\n\n")

    chat_area.config(state="disabled")
    chat_area.see(tk.END)

    entry.delete(0, tk.END)
# Clear Chat Function
def clear_chat():
    chat_area.config(state="normal")
    chat_area.delete("1.0", tk.END)
    chat_area.config(state="disabled")

# Text Preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

faq = {
    "What are the college timings?": "College timings are 9:00 AM to 5:00 PM.",
    "Where is the library?": "The library is located on the first floor.",
    "How can I pay my fees?": "You can pay fees online or at the accounts office.",
    "Where is the hostel?": "The hostel is behind the main academic building.",
    "What are the office timings?": "Office timings are 10:00 AM to 5:00 PM.",
    "How can I contact the HOD?": "You can contact the HOD through the department office.",
    "Where is the canteen?": "The canteen is near the playground.",
    "How can I apply for admission?": "You can apply through the college admission portal.",
    "Where is the computer department?": "The Computer Engineering Department is on the second floor.",
    "What is Artificial Intelligence?": "Artificial Intelligence is the simulation of human intelligence by machines."
}

# Main Window
root = tk.Tk()
root.title("FAQ Chatbot")
root.geometry("700x550")
root.resizable(False, False)

title = tk.Label(
    root,
    text="FAQ Chatbot",
    font=("Arial", 20, "bold")
)
title.pack(pady=10)

# Chat Area
chat_area = scrolledtext.ScrolledText(
    root,
    width=80,
    height=20,
    state="disabled",
    font=("Arial", 10)
)
chat_area.pack(pady=10)

# Input Frame
frame = tk.Frame(root)
frame.pack()

entry = tk.Entry(
    frame,
    width=55,
    font=("Arial", 12)
)
entry.grid(row=0, column=0, padx=10)

send_btn = tk.Button(
    frame,
    text="Send",
    width=12,
    bg="green",
    fg="white",
    command=send_message
)
send_btn.grid(row=0, column=1)

clear_btn = tk.Button(
    root,
    text="Clear Chat",
    width=15,
    bg="red",
    fg="white",
    command=clear_chat
)
clear_btn.pack(pady=10)

root.mainloop()