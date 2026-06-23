zero_shot_prompt = """
Classify the customer support ticket into one category:

Categories:
- Bug
- Feature Request
- Billing
- Other

Only return the category name.

Ticket:
{ticket}
"""