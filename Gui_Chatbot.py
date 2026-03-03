import random
import json
import pickle
import numpy as np
import nltk
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import scrolledtext

# Load trained model and files
intents = json.loads(open('intents.json').read())
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model = load_model('chatbot_model.h5')

# Text processing
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    return sentence_words

def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]
    results = [[i, r] for i, r in enumerate(res) if r > 0.25]

    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []

    for r in results:
        return_list.append(classes[r[0]])

    return return_list

def get_response(ints):
    tag = ints[0]
    for i in intents['intents']:
        if i['tag'] == tag:
            return random.choice(i['responses'])

# GUI Function
def send_message():
    user_input = entry_box.get()
    chat_window.insert(tk.END, "You: " + user_input + "\n")
    entry_box.delete(0, tk.END)

    ints = predict_class(user_input)

    if ints:
        response = get_response(ints)
    else:
        response = "I don't understand."

    chat_window.insert(tk.END, "Bot: " + response + "\n\n")
    chat_window.yview(tk.END)

# Create Window
window = tk.Tk()
window.title("AI Chatbot")
window.geometry("500x500")

chat_window = scrolledtext.ScrolledText(window, wrap=tk.WORD)
chat_window.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

entry_box = tk.Entry(window, width=40)
entry_box.pack(padx=10, pady=5, side=tk.LEFT, fill=tk.X, expand=True)

send_button = tk.Button(window, text="Send", command=send_message)
send_button.pack(padx=10, pady=5, side=tk.RIGHT)

window.mainloop()