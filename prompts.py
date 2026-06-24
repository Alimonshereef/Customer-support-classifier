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

#-------------------------------------------------------------------------------------------------------------------------


few_shot_prompt = """
Classify ticket into:
Bug
Feature Request
Billing
Other

Rules:
- Return ONLY the category name
- Do not explain
- Do not write sentences


Examples:

App crashes after update -> Bug
Login page freezes -> Bug

Refund still pending -> Billing
Charged twice for subscription -> Billing

Add dark mode -> Feature Request
Please support voice commands -> Feature Request

How do I reset password? -> Other
Where can I change email? -> Other

Ticket: {ticket}
Category:
"""

#-----------------------------------------------------------------------------------------------------------


cot_prompt = """
Classify the support ticket.

Categories:
- Bug
- Feature Request
- Billing
- Other

Think step by step before deciding.


Rules:
- Return ONLY the category name
- Do not explain
- Do not write sentences


Examples:

Ticket: Refund still pending
Reasoning: Refunds are payment related issues.
Category: Billing

Ticket: App crashes after update
Reasoning: Crashing indicates software malfunction.
Category: Bug

Ticket: Please add dark mode
Reasoning: User is requesting a new feature.
Category: Feature Request

Ticket: How do I reset password?
Reasoning: User is asking for help information.
Category: Other

Now classify this ticket.

Ticket: {ticket}

Reasoning:
"""