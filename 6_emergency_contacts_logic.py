"""
Emergency Contacts Logic
First Aid Guide AI

Functions:
1. Load contacts
2. Save contacts
3. Add and delete contacts
4. Create emergency messages
5. Screen for possible emergencies using ML and rules
"""

import json
import re
from pathlib import Path
from urllib.parse import quote

from emergency_detection import screen_emergency


# File used to store emergency contacts
CONTACT_FILE = Path(__file__).resolve().parent / "emergency_contacts.json"




def load_contacts():
    if not CONTACT_FILE.exists():
        return []

    try:
        with open(CONTACT_FILE, "r", encoding="utf-8") as file:
            contacts = json.load(file)

        return contacts if isinstance(contacts, list) else []

    except (json.JSONDecodeError, OSError):
        return []



def save_contacts(contacts):
    with open(CONTACT_FILE, "w", encoding="utf-8") as file:
        json.dump(contacts, file, indent=4, ensure_ascii=False)



def validate_contact(name, phone, contacts):
    name = (name or "").strip()
    phone = (phone or "").strip()

    if not name:
        return "Please enter a name."

    if not re.fullmatch(r"\+?[0-9][0-9\s()-]{5,18}", phone):
        return "Please enter a valid-looking phone number."


    normalized_phone = re.sub(r"[\s()-]", "", phone)

    for contact in contacts:
        saved_phone = re.sub(
            r"[\s()-]",
            "",
            contact.get("phone", "")
        )

        if normalized_phone == saved_phone:
            return "This phone number already exists."

    return None



def add_contact(name, relationship, phone):
    contacts = load_contacts()

    error = validate_contact(name, phone, contacts)

    if error:
        return False, error

    contact = {
        "name": name.strip(),
        "relationship": (relationship or "").strip(),
        "phone": phone.strip()
    }

    contacts.append(contact)

    try:
        save_contacts(contacts)

    except OSError:
        return False, "Unable to save the contact."

    return True, "Emergency contact added successfully."



def delete_contact(index):
    contacts = load_contacts()

    if index < 0 or index >= len(contacts):
        return False

    contacts.pop(index)

    try:
        save_contacts(contacts)

    except OSError:
        return False

    return True


#
def prepare_alert_message(contact, situation):
    name = contact.get("name", "there")
    situation = (situation or "").strip() or "Help needed"

    return (
        "EMERGENCY ALERT\n\n"
        f"Hello {name},\n"
        "I may need assistance.\n\n"
        f"Situation: {situation}\n\n"
        "Please contact me as soon as possible."
    )



def make_sms_link(phone, message):
    phone = re.sub(r"[\s()-]", "", phone)

    return f"sms:{phone}?body={quote(message)}"



def check_emergency(description):
  
    result = screen_emergency(description)


    return {
        "emergency": result.get("emergency", False),
        "level": result.get("level", "unknown"),
        "message": result.get("message", ""),
        "categories": result.get("categories", []),
        "disclaimer": (
            "This screening is not a medical diagnosis and may miss "
            "emergencies. If symptoms are severe, sudden, or concerning, "
            "seek urgent medical help."
        )
    }


if __name__ == "__main__":
    print("Emergency Contacts Module")

    contacts = load_contacts()
    print("Saved contacts:", len(contacts))

    description = input(
        "\nDescribe the emergency situation: "
    ).strip()

    result = check_emergency(description)

    print("\nEmergency Screening Result")
    print("--------------------------")
    print("Emergency:", result["emergency"])
    print("Level:", result["level"])
    print("Categories:", result["categories"])
    print("Message:", result["message"])
    print("Disclaimer:", result["disclaimer"])
