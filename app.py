import csv
import time
import tiktoken
from ollama import chat

from tickets import tickets
from prompts import zero_shot_prompt,few_shot_prompt,cot_prompt

# Tokenizer

encoding = tiktoken.get_encoding("cl100k_base")

# Log File

logfile = "logsv3.csv"

# Create CSV Header

with open(logfile, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "ticket",
        "expected",
        "predicted",
        "input_tokens",
        "output_tokens",
        "response_time",
    ])

# Accuracy Counter

correct = 0

# Process Tickets

for ticket, expected in tickets:

    # Create Prompt

    prompt = cot_prompt.format(ticket=ticket)

    # Count Input Tokens

    input_tokens = len(encoding.encode(prompt))

    # Timer Start

    start_time = time.time()

    # Ollama Call

    response = chat(
        model="mistral:7b-instruct-q3_K_M",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # Timer End

    end = time.time()

    # Extract Output

    output_text = response["message"]["content"].strip()

    categories = ["Bug", "Feature Request", "Billing", "Other"]

    predicted_category = "Unknown"

    for category in categories:
        if category.lower() in output_text.lower():
            predicted_category = category
            break

    # Count Output Tokens

    output_tokens = len(encoding.encode(output_text))

    # Response Time

    response_time = round(end - start_time, 2)

    # Accuracy Check

    if predicted_category.lower() == expected.lower():
        correct += 1
        
    # Print Results

    print("\n--------------------------")
    print("Ticket:", ticket)
    print("Expected:", expected)
    print("Predicted:", predicted_category)
    print("Input Tokens:", input_tokens)
    print("Output Tokens:", output_tokens)
    print("Response Time:", response_time, "sec")

    # Save to CSV

    with open(logfile, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            ticket,
            expected,
            predicted_category,
            input_tokens,
            output_tokens,
            response_time
        ])

# Final Accuracy

accuracy = (correct / len(tickets)) * 100

print("\n==========================")
print("FINAL ACCURACY:", accuracy, "%")