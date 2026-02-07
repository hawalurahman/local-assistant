import os
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
from kokoro import KPipeline
from openai import OpenAI
import torch

# 1. Initialize Kokoro Pipeline (English)
# 'a' stands for American English; 'b' for British
pipeline = KPipeline(lang_code='a') 

# 2. Setup LM Studio Connection
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

def speak_with_kokoro(text):
    print()
    print("AI is speaking...")
    print()
    # Generate audio chunks (af_heart is a popular soft female voice)
    # Other voices: af_bella, am_adam, am_echo
    generator = pipeline(text, voice='af_nicole,af_heart', speed=1.3, split_pattern=r'\n+')
    
    for i, (gs, ps, audio) in enumerate(generator):
        # Play directly to Mac speakers
        sd.play(audio, 24000)
        sd.wait()

def listen():
    r = sr.Recognizer()

    # 1. pause_threshold (Default is 0.8)
    # This is the most important one. It's the seconds of non-speaking audio 
    # allowed before a phrase is considered complete.
    # r.pause_threshold = 0.8  # Give yourself 2 full seconds to think/pause
    
    # 2. phrase_threshold (Default is 0.3)
    # Minimum seconds of speaking audio before it considers it a phrase.
    # Lowering this slightly can make it feel more responsive to short words.
    # r.phrase_threshold = 0.25
    
    # 3. non_speaking_duration (Default is 0.5)
    # Seconds of non-speaking audio to keep on both sides of the phrase.
    # r.non_speaking_duration = 0.2

    with sr.Microphone() as source:
        print("\n--- Listening ---")
        audio = r.listen(source)
    try:
        text = r.recognize_google(audio)
        print(f"Halim said: {text}")
        print()
        return text
    except:
        return None

import re

def clean_text_for_kokoro(text):
    # 1. This regex matches emojis
    emoji_pattern = re.compile(
        "["
        "\U0001f600-\U0001f64f"
        "\U0001f300-\U0001f5ff"
        "\U0001f680-\U0001f6ff"
        "\U0001f1e0-\U0001f1ff"
        "\U00002702-\U000027b0"
        "\U000024c2-\U0001f251"
        "]+", flags=re.UNICODE
    )
    
    # Remove emojis
    text = emoji_pattern.sub(r'', text)
    
    # 2. Fix Newlines: Ensure there are no double-newlines 
    # that make the AI pause for too long.
    text = text.replace("\n\n", ". ") 
    text = text.replace("*", "")
    text = text.replace(".", ". . .") # Add extra dots to create a more natural pause effect
    
    # 3. Clean up extra spaces
    text = " ".join(text.split())
    
    return text

print("Kokoro Assistant Ready!")

while True:
    user_query = listen()
    if user_query:
        # Define your System Prompt here
        # This tells the AI who it is and how to behave.
        system_prompt = """You are my friend. Answer straightforwardly and concisely."""

        # Get response from LM Studio
        response = client.chat.completions.create(
            model="gemma-3-1b-it-qat", # Ensure this matches 'lms ps'
            messages=[
                {"role": "system", "content": system_prompt}, # 1. The System Prompt
                {"role": "user", "content": user_query}
            ],
            # temperature=1.5,   # 2. Creativity (0.0 = Boring/Fact, 1.0+ = Creative/Random)
            max_tokens=256     # 3. Response Length (150 tokens is about 100 words)
        )
        
        ai_text = response.choices[0].message.content
        print(f"Gemma said: {ai_text}")

        cleaned_answer = clean_text_for_kokoro(ai_text)
        
        # Speak the response
        speak_with_kokoro(cleaned_answer)
