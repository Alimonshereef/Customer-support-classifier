# import csv
# import time
# import tiktoken
# from ollama import chat

# from tickets import tickets
# from prompts import zero_shot_prompt,few_shot_prompt,cot_prompt

# # Tokenizer

# encoding = tiktoken.get_encoding("cl100k_base")

# # Log File

# logfile = "logsv3.csv"

# # Create CSV Header

# with open(logfile, "w", newline="", encoding="utf-8") as f:
#     writer = csv.writer(f)

#     writer.writerow([
#         "ticket",
#         "expected",
#         "predicted",
#         "input_tokens",
#         "output_tokens",
#         "response_time",
#     ])

# # Accuracy Counter

# correct = 0

# # Process Tickets

# for ticket, expected in tickets:

#     # Create Prompt

#     prompt = cot_prompt.format(ticket=ticket)

#     # Count Input Tokens

#     input_tokens = len(encoding.encode(prompt))

#     # Timer Start

#     start_time = time.time()

#     # Ollama Call

#     response = chat(
#         model="mistral:7b-instruct-q3_K_M",
#         messages=[
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     )

#     # Timer End

#     end = time.time()

#     # Extract Output

#     output_text = response["message"]["content"].strip()

#     categories = ["Bug", "Feature Request", "Billing", "Other"]

#     predicted_category = "Unknown"

#     for category in categories:
#         if category.lower() in output_text.lower():
#             predicted_category = category
#             break

#     # Count Output Tokens

#     output_tokens = len(encoding.encode(output_text))

#     # Response Time

#     response_time = round(end - start_time, 2)

#     # Accuracy Check

#     if predicted_category.lower() == expected.lower():
#         correct += 1
        
#     # Print Results

#     print("\n--------------------------")
#     print("Ticket:", ticket)
#     print("Expected:", expected)
#     print("Predicted:", predicted_category)
#     print("Input Tokens:", input_tokens)
#     print("Output Tokens:", output_tokens)
#     print("Response Time:", response_time, "sec")

#     # Save to CSV

#     with open(logfile, "a", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)

#         writer.writerow([
#             ticket,
#             expected,
#             predicted_category,
#             input_tokens,
#             output_tokens,
#             response_time
#         ])

# # Final Accuracy

# accuracy = (correct / len(tickets)) * 100

# print("\n==========================")
# print("FINAL ACCURACY:", accuracy, "%")


import time
import pandas as pd
import tiktoken

from ollama import chat

from tickets import tickets
from prompts import prompts

# =========================
# MODEL CONFIGURATION
# =========================

MODEL_ID = "mistral:7b-instruct-q3_K_M"

# =========================
# TOKENIZER
# =========================

encoding = tiktoken.get_encoding("cl100k_base")

# =========================
# CATEGORY PARSER
# =========================

def parse_category(raw_output):

    categories = [
        "Bug",
        "Feature Request",
        "Billing",
        "Other"
    ]

    cleaned = raw_output.strip()

    # Special handling for CoT outputs
    if "FINAL_CATEGORY:" in cleaned:

        cleaned = cleaned.split(
            "FINAL_CATEGORY:"
        )[-1].strip()

    # Extract valid category
    for category in categories:

        if category.lower() in cleaned.lower():
            return category

    return "Unknown"

# =========================
# RESULTS STORAGE
# =========================

results = []

print(
    f"\n🚀 Starting Benchmark Using Model: "
    f"{MODEL_ID}\n"
)

# =========================
# MAIN EVALUATION LOOP
# =========================

for ticket_text, ground_truth in tickets:

    print("\n===================================")
    print("Processing Ticket:")
    print(ticket_text)
    print("===================================")

    ticket_result = {
        "ticket": ticket_text,
        "ground_truth": ground_truth
    }

    # =========================
    # LOOP THROUGH PROMPTS
    # =========================

    for version_name, prompt_template in prompts.items():

        # -------------------------
        # CREATE FULL PROMPT
        # -------------------------

        system_prompt = prompt_template["system"]

        user_prompt = prompt_template[
            "user_template"
        ].format(
            ticket_text=ticket_text
        )

        full_prompt = (
            system_prompt
            + "\n\n"
            + user_prompt
        )

        # -------------------------
        # INPUT TOKENS
        # -------------------------

        input_tokens = len(
            encoding.encode(full_prompt)
        )

        # -------------------------
        # TIMER START
        # -------------------------

        start_time = time.time()

        # -------------------------
        # OLLAMA API CALL
        # -------------------------

        response = chat(
            model=MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": full_prompt
                }
            ]
        )

        # -------------------------
        # TIMER END
        # -------------------------

        end_time = time.time()

        # -------------------------
        # RAW OUTPUT
        # -------------------------

        raw_output = response[
            "message"
        ]["content"]

        # -------------------------
        # PARSE CATEGORY
        # -------------------------

        predicted_category = parse_category(
            raw_output
        )

        # -------------------------
        # OUTPUT TOKENS
        # -------------------------

        output_tokens = len(
            encoding.encode(raw_output)
        )

        # -------------------------
        # RESPONSE TIME
        # -------------------------

        response_time = round(
            end_time - start_time,
            2
        )

        # -------------------------
        # ACCURACY CHECK
        # -------------------------

        is_correct = (
            predicted_category.lower()
            ==
            ground_truth.lower()
        )

        # -------------------------
        # SAVE RESULTS
        # -------------------------

        ticket_result[
            f"{version_name}_pred"
        ] = predicted_category

        ticket_result[
            f"{version_name}_correct"
        ] = is_correct

        ticket_result[
            f"{version_name}_input_tok"
        ] = input_tokens

        ticket_result[
            f"{version_name}_output_tok"
        ] = output_tokens

        ticket_result[
            f"{version_name}_response_time"
        ] = response_time

        # -------------------------
        # PRINT RESULTS
        # -------------------------

        print("\n--------------------------")
        print("Prompt Version:", version_name)
        print("Expected:", ground_truth)
        print("Predicted:", predicted_category)
        print("Input Tokens:", input_tokens)
        print("Output Tokens:", output_tokens)
        print("Response Time:", response_time, "sec")

    # Save ticket result
    results.append(ticket_result)

# =========================
# CREATE DATAFRAME
# =========================

df = pd.DataFrame(results)

# =========================
# FINAL BENCHMARK REPORT
# =========================

print("\n===================================")
print("📊 FINAL BENCHMARK REPORT")
print("===================================")

benchmark_summary = []

for version_name in prompts.keys():

    accuracy = (
        df[f"{version_name}_correct"].mean()
        * 100
    )

    avg_input_tokens = (
        df[f"{version_name}_input_tok"].mean()
    )

    avg_output_tokens = (
        df[f"{version_name}_output_tok"].mean()
    )

    avg_response_time = (
        df[f"{version_name}_response_time"].mean()
    )

    benchmark_summary.append([
        version_name,
        round(accuracy, 2),
        round(avg_input_tokens, 2),
        round(avg_output_tokens, 2),
        round(avg_response_time, 2)
    ])

    print(f"\n📈 Prompt Version: {version_name}")

    print(f"Accuracy: {accuracy:.2f}%")

    print(
        f"Average Input Tokens: "
        f"{avg_input_tokens:.2f}"
    )

    print(
        f"Average Output Tokens: "
        f"{avg_output_tokens:.2f}"
    )

    print(
        f"Average Response Time: "
        f"{avg_response_time:.2f} sec"
    )

# =========================
# SAVE BENCHMARK CSV
# =========================

benchmark_df = pd.DataFrame(
    benchmark_summary,
    columns=[
        "Prompt Version",
        "Accuracy",
        "Avg Input Tokens",
        "Avg Output Tokens",
        "Avg Response Time"
    ]
)

benchmark_df.to_csv(
    "benchmark_results.csv",
    index=False
)

# =========================
# DETAILED PREDICTIONS
# =========================

print("\n===================================")
print("📄 DETAILED PREDICTIONS")
print("===================================")

print(df[
    [
        "ticket",
        "ground_truth",
        "v1_zero_shot_pred",
        "v2_few_shot_pred",
        "v3_chain_of_thought_pred"
    ]
])

print("\n✅ Benchmark Results Saved:")
print("benchmark_results.csv")

