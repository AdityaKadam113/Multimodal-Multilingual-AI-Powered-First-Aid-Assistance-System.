"""
Professional Care Guidance
First Aid Guide AI

Purpose:
Assess the situation and recommend appropriate next steps.
Uses ML and rule-based emergency screening.
This module does not diagnose medical conditions.
"""

from emergency_detection import screen_emergency


# 1. Guidance messages
GUIDANCE = {
    "life_threatening": {
        "urgency": "Immediate",
        "message": (
            "Call 112 immediately if someone is not breathing normally "
            "or is unresponsive. Follow emergency dispatcher instructions."
        )
    },

    "critical": {
        "urgency": "Immediate",
        "message": (
            "Potential emergency detected. Call 112 if urgent help is "
            "needed. Do not delay medical care."
        )
    },

    "prompt_assessment": {
        "urgency": "Prompt",
        "message": (
            "Seek prompt medical assessment. Monitor for worsening "
            "symptoms and seek emergency help if necessary."
        )
    },

    "no_critical_pattern": {
        "urgency": "Uncertain",
        "message": (
            "No emergency warning was identified by this screening. "
            "This does not rule out a serious condition. Seek medical "
            "advice if symptoms are severe, sudden, worsening, or concerning."
        )
    },
}


# 2. Main assessment function
def assess_care_guidance(situation, breathing, responsive, worsening):

    # Step 1: Validate the situation
    if not isinstance(situation, str) or not situation.strip():
        return {
            "valid": False,
            "error": (
                "Please describe the situation. "
                "Call 112 if someone is in immediate danger."
            )
        }

    # Step 2: Validate answers
    answers = [breathing, responsive, worsening]

    if any(
        not isinstance(answer, str)
        or answer.strip().lower() not in ["yes", "no", "not sure"]
        for answer in answers
    ):
        return {
            "valid": False,
            "error": "Answers must be Yes, No, or Not sure."
        }

    # Normalize answers
    breathing, responsive, worsening = [
        answer.strip().lower()
        for answer in answers
    ]

    # Step 3: Prepare text for emergency screening
    text = situation.strip()

    if breathing == "no":
        text += " The person is not breathing normally."

    if responsive == "no":
        text += " The person is unresponsive."

    if worsening == "yes":
        text += " The symptoms are severe or worsening."

    # Step 4: Screen for emergency warning signs
    try:
        result = screen_emergency(text)

        if (
            not isinstance(result, dict)
            or not isinstance(result.get("emergency"), bool)
            or not isinstance(result.get("level"), str)
        ):
            raise ValueError("Invalid emergency screening result.")

    except Exception:
        return {
            "valid": False,
            "status": "screening_unavailable",
            "error": (
                "Emergency screening is unavailable. "
                "If someone may be in danger, call 112 immediately."
            )
        }

    # Step 5: Decide the guidance level
    if breathing == "no" or responsive == "no":
        status = "life_threatening"

    elif result["emergency"]:
        status = "critical"

    elif (
        worsening in ["yes", "not sure"]
        or breathing == "not sure"
        or responsive == "not sure"
    ):
        status = "prompt_assessment"

    else:
        status = "no_critical_pattern"

    # Step 6: Return the guidance
    return {
        "valid": True,
        "status": status,
        "screening_result": result,
        "guidance": GUIDANCE[status],
        "disclaimer": (
            "This tool provides preliminary guidance, not a diagnosis. "
            "A lack of detected warning signs does not guarantee safety. "
            "Seek professional medical help when needed."
        )
    }


# 3. Test independently
if __name__ == "__main__":

    situation = input("Describe the situation: ")

    breathing = input(
        "Is the person breathing normally? (yes/no/not sure): "
    )

    responsive = input(
        "Is the person responsive? (yes/no/not sure): "
    )

    worsening = input(
        "Are the symptoms severe or worsening? (yes/no/not sure): "
    )

    result = assess_care_guidance(
        situation,
        breathing,
        responsive,
        worsening
    )

    print("\nProfessional Care Guidance")
    print("--------------------------")

    if result["valid"]:
        print("Status:", result["status"])
        print("Urgency:", result["guidance"]["urgency"])
        print("Guidance:", result["guidance"]["message"])
        print("Screening:", result["screening_result"])
        print("Disclaimer:", result["disclaimer"])

    else:
        print("Error:", result["error"])