# zero_shot_prompt = """
# Classify the customer support ticket into one category:

# Categories:
# - Bug
# - Feature Request
# - Billing
# - Other

# Only return the category name.

# Ticket:
# {ticket}
# """

# #-------------------------------------------------------------------------------------------------------------------------


# few_shot_prompt = """
# Classify ticket into:
# Bug
# Feature Request
# Billing
# Other

# Rules:
# - Return ONLY the category name
# - Do not explain
# - Do not write sentences


# Examples:

# App crashes after update -> Bug
# Login page freezes -> Bug

# Refund still pending -> Billing
# Charged twice for subscription -> Billing

# Add dark mode -> Feature Request
# Please support voice commands -> Feature Request

# How do I reset password? -> Other
# Where can I change email? -> Other

# Ticket: {ticket}
# Category:
# """

# #-----------------------------------------------------------------------------------------------------------


# cot_prompt = """
# Classify the support ticket.

# Categories:
# - Bug
# - Feature Request
# - Billing
# - Other

# Think step by step before deciding.


# Rules:
# - Return ONLY the category name
# - Do not explain
# - Do not write sentences


# Examples:

# Ticket: Refund still pending
# Reasoning: Refunds are payment related issues.
# Category: Billing

# Ticket: App crashes after update
# Reasoning: Crashing indicates software malfunction.
# Category: Bug

# Ticket: Please add dark mode
# Reasoning: User is requesting a new feature.
# Category: Feature Request

# Ticket: How do I reset password?
# Reasoning: User is asking for help information.
# Category: Other

# Now classify this ticket.

# Ticket: {ticket}

# Reasoning:
# """

prompts = {
    "v1_zero_shot": {
        "system": (
            "You are an AI assistant that classifies inbound customer support tickets. "
            "Your task is to analyze the ticket and output exactly one of the following categories:\n"
            "- Bug\n- Feature Request\n- Billing\n- Other\n\n"
            "Do not include any introductory or concluding text. Output only the category name."
        ),
        "user_template": "User Ticket: \"{ticket_text}\"\nCategory:"
    },
    "v2_few_shot": {
        "system": (
            "You are an AI assistant that classifies inbound customer support tickets into one of these categories: Bug, Feature Request, Billing, Other.\n"
            "Output only the category name."
        ),
        "user_template": (
            "Examples:\n"
            "Ticket: \"The checkout page throws a 500 error when I submit.\"\nCategory: Bug\n\n"
            "Ticket: \"We need a way to export data directly to Google Sheets.\"\nCategory: Feature Request\n\n"
            "Ticket: \"Where can I update my credit card details?\"\nCategory: Billing\n\n"
            "Ticket: \"What are your holiday support hours?\"\nCategory: Other\n\n"
            "User Ticket: \"{ticket_text}\"\nCategory:"
        )
    },
    "v3_chain_of_thought": {
        "system": (
            "You are an AI assistant that classifies inbound customer support tickets into one of these categories: Bug, Feature Request, Billing, Other.\n\n"
            "Process the ticket using the following steps:\n"
            "1. Identify the core user problem or request.\n"
            "2. Evaluate if it aligns with software malfunction (Bug), a new capability desire (Feature Request), money/invoices (Billing), or general inquiries/praise (Other).\n"
            "3. State your reasoning briefly.\n"
            "4. Output the final category on a new line prefixed with 'FINAL_CATEGORY:'."
        ),
        "user_template": "User Ticket: \"{ticket_text}\""
    }
}