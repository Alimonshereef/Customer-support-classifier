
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
