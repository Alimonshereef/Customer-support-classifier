import csv
import time
import tiktoken
from ollama import chat

from tickets import tickets
from prompts import zero_shot_prompt

# Tokenizer

encoding = tiktoken.get_encoding("cl100k_base")

# Log File

logfile = "logs.csv"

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

    prompt = zero_shot_prompt.format(ticket=ticket)

    # Count Input Tokens

    input_tokens = len(encoding.encode(prompt))

    # Timer Start

    start_time = time.time()

    # Ollama Call

    response = chat(
        model="phi3",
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

    # Count Output Tokens

    output_tokens = len(encoding.encode(output_text))

    # Response Time

    response_time = round(end - start_time, 2)

    # Accuracy Check

    if output_text.lower() == expected.lower():
        correct += 1

    # Print Results

    print("\n--------------------------")
    print("Ticket:", ticket)
    print("Expected:", expected)
    print("Predicted:", output_text)
    print("Input Tokens:", input_tokens)
    print("Output Tokens:", output_tokens)
    print("Response Time:", response_time, "sec")

    # Save to CSV

    with open(logfile, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            ticket,
            expected,
            output_text,
            input_tokens,
            output_tokens,
            response_time
        ])

# Final Accuracy

accuracy = (correct / len(tickets)) * 100

print("\n==========================")
print("FINAL ACCURACY:", accuracy, "%")