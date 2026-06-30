import time
import pandas as pd
import tiktoken
import streamlit as st

from ollama import chat

from tickets import tickets
from prompts import prompts

# ====================================
# PAGE CONFIG
# ====================================

st.set_page_config(
    page_title="LLM Prompt Benchmark",
    layout="wide"
)

st.title("LLM Prompt Benchmark Dashboard")

st.markdown(
    """
Compare Zero-shot, Few-shot, and Chain-of-Thought prompting
using Ollama + Mistral.
"""
)

# ====================================
# SIDEBAR
# ====================================

st.sidebar.header("⚙️ Configuration")

MODEL_ID = st.sidebar.selectbox(
    "Select Model",
    [
        "mistral:7b-instruct-q3_K_M",
        "phi3",
        "llama3"
    ]
)

# ====================================
# TOKENIZER
# ====================================

encoding = tiktoken.get_encoding(
    "cl100k_base"
)

# ====================================
# CATEGORY PARSER
# ====================================

def parse_category(raw_output):

    categories = [
        "Bug",
        "Feature Request",
        "Billing",
        "Other"
    ]

    cleaned = raw_output.strip()

    if "FINAL_CATEGORY:" in cleaned:

        cleaned = cleaned.split(
            "FINAL_CATEGORY:"
        )[-1].strip()

    for category in categories:

        if category.lower() in cleaned.lower():
            return category

    return "Unknown"

# ====================================
# RUN BENCHMARK BUTTON
# ====================================

if st.button(" Run Benchmark"):

    results = []

    progress_bar = st.progress(0)

    total_tasks = (
        len(tickets)
        *
        len(prompts)
    )

    current_task = 0

    st.subheader(" Running Evaluations...")

    # ====================================
    # MAIN LOOP
    # ====================================

    for ticket_text, ground_truth in tickets:

        ticket_result = {
            "ticket": ticket_text,
            "ground_truth": ground_truth
        }

        for version_name, prompt_template in prompts.items():

            # --------------------------
            # BUILD PROMPT
            # --------------------------

            system_prompt = prompt_template[
                "system"
            ]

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

            # --------------------------
            # TOKEN COUNT
            # --------------------------

            input_tokens = len(
                encoding.encode(full_prompt)
            )

            # --------------------------
            # TIMER START
            # --------------------------

            start_time = time.time()

            # --------------------------
            # MODEL CALL
            # --------------------------

            response = chat(
                model=MODEL_ID,
                messages=[
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ]
            )

            # --------------------------
            # TIMER END
            # --------------------------

            end_time = time.time()

            raw_output = response[
                "message"
            ]["content"]

            predicted_category = parse_category(
                raw_output
            )

            output_tokens = len(
                encoding.encode(raw_output)
            )

            response_time = round(
                end_time - start_time,
                2
            )

            is_correct = (
                predicted_category.lower()
                ==
                ground_truth.lower()
            )

            # --------------------------
            # SAVE RESULTS
            # --------------------------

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

            # --------------------------
            # UPDATE PROGRESS
            # --------------------------

            current_task += 1

            progress_bar.progress(
                current_task / total_tasks
            )

        results.append(ticket_result)

    # ====================================
    # DATAFRAME
    # ====================================

    df = pd.DataFrame(results)

    # ====================================
    # BENCHMARK SUMMARY
    # ====================================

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

        benchmark_summary.append({
            "Prompt Version": version_name,
            "Accuracy": round(accuracy, 2),
            "Avg Input Tokens": round(avg_input_tokens, 2),
            "Avg Output Tokens": round(avg_output_tokens, 2),
            "Avg Response Time": round(avg_response_time, 2)
        })

    benchmark_df = pd.DataFrame(
        benchmark_summary
    )

    # ====================================
    # SHOW RESULTS
    # ====================================

    st.success(" Benchmark Completed")

    st.subheader("Benchmark Summary")

    st.dataframe(
        benchmark_df,
        use_container_width=True
    )

    # ====================================
    # CHARTS
    # ====================================

    st.subheader(" Accuracy Comparison")

    st.bar_chart(
        benchmark_df.set_index(
            "Prompt Version"
        )["Accuracy"]
    )

    st.subheader(" Response Time Comparison")

    st.bar_chart(
        benchmark_df.set_index(
            "Prompt Version"
        )["Avg Response Time"]
    )

    st.subheader("Token Usage Comparison")

    token_df = benchmark_df.set_index(
        "Prompt Version"
    )[
        [
            "Avg Input Tokens",
            "Avg Output Tokens"
        ]
    ]

    st.bar_chart(token_df)

    # ====================================
    # DETAILED PREDICTIONS
    # ====================================

    st.subheader(" Detailed Predictions")

    st.dataframe(
        df,
        use_container_width=True
    )

    # ====================================
    # DOWNLOAD CSV
    # ====================================

    csv_data = benchmark_df.to_csv(
        index=False
    )

    st.download_button(
        label=" Download Benchmark CSV",
        data=csv_data,
        file_name="benchmark_results.csv",
        mime="text/csv"
    )