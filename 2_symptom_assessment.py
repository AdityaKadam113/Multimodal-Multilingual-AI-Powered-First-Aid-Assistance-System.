from dotenv import load_dotenv

from create_memory_with_llm import ask_question

# Load environment variables
load_dotenv()

print("\n===== FIRST AID SYMPTOM ASSESSMENT =====")
print("For life-threatening emergencies in India, call 112.")

# Get symptoms from the user
symptoms = input("\nDescribe the symptoms or injury: ")

# Check for emergency warning signs
if any(word in symptoms.lower() for word in [
    "unconscious",
    "not breathing",
    "can't breathe",
    "cannot breathe",
    "severe bleeding"
]):
    print("\nWARNING: This may be an emergency.")
    print("Call 112 immediately if the person is in danger.")

# Ask the existing chatbot
question = f"""
The person reports these symptoms or injuries: {symptoms}

Use the First Aid Guide PDF to provide relevant first-aid guidance.
Give simple, step-by-step instructions.
Do not diagnose the person.
Explain when professional medical help is needed.
"""

answer = ask_question(question)

# Display the answer
print("\n===== FIRST AID GUIDANCE =====\n")
print(answer)

