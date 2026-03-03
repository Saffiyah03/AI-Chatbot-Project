import random
import json
import pickle
import numpy as np
import nltk
from tensorflow.keras.models import load_model

# Load files
intents = json.loads(open('intents.json').read())
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model = load_model('chatbot_model.h5')

# Clean up sentence
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    return sentence_words

# Convert sentence to bag of words
def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

# Predict class
def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]))[0]
    results = [[i, r] for i, r in enumerate(res) if r > 0.25]

    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []

    for r in results:
        return_list.append(classes[r[0]])

    return return_list

# Get response
def get_response(ints):
    tag = ints[0]
    for i in intents['intents']:
        if i['tag'] == tag:
            return random.choice(i['responses'])

# Chat loop
print("🤖 Chatbot is running! Type 'quit' to stop.")

while True:
    message = input("You: ")
    if message.lower() == "quit":
        break

    ints = predict_class(message)
    if ints:
        res = get_response(ints)
        print("Bot:", res)
    else:
        print("Bot: I don't understand.")