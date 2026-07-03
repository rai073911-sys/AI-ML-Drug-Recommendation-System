import tkinter as tk
from tkinter import ttk

from recommender import (
    recommend_content,
    recommend_collaborative,
    recommend_hybrid,
    check_drug_interactions
)

# ==========================================
# Create Main Window
# ==========================================

root = tk.Tk()
root.title("AI-ML Drug Recommendation System")
root.geometry("900x700")
root.resizable(False, False)

# ==========================================
# Title
# ==========================================

title = ttk.Label(
    root,
    text="AI-ML Drug Recommendation System",
    font=("Arial", 22, "bold")
)
title.pack(pady=20)

# ==========================================
# Symptoms
# ==========================================

ttk.Label(
    root,
    text="Enter Symptoms:",
    font=("Arial", 12)
).pack()

symptom_entry = ttk.Entry(root, width=60)
symptom_entry.pack(pady=8)

# ==========================================
# Patient ID
# ==========================================

ttk.Label(
    root,
    text="Enter Patient ID:",
    font=("Arial", 12)
).pack()

patient_entry = ttk.Entry(root, width=30)
patient_entry.pack(pady=8)

# ==========================================
# Results Area
# ==========================================

ttk.Label(
    root,
    text="Results",
    font=("Arial", 14, "bold")
).pack(pady=10)

result_text = tk.Text(
    root,
    width=90,
    height=18,
    font=("Consolas", 10),
    wrap="word"
)
result_text.pack(pady=10)

# ==========================================
# Functions
# ==========================================

def run_content_based():

    result_text.delete("1.0", tk.END)

    symptoms = symptom_entry.get().strip()

    if not symptoms:
        result_text.insert(tk.END, "Please enter symptoms.")
        return

    recommendations = recommend_content(symptoms)

    result_text.insert(
        tk.END,
        "========== Content-Based Recommendations ==========\n\n"
    )

    for i, rec in enumerate(recommendations, start=1):

        result_text.insert(tk.END, f"Recommendation #{i}\n")
        result_text.insert(tk.END, f"Drug       : {rec['Drug']}\n")
        result_text.insert(tk.END, f"Disease    : {rec['Disease']}\n")
        result_text.insert(tk.END, f"Confidence : {rec['Confidence']}%\n")
        result_text.insert(tk.END, f"Reason     : {rec['Reason']}\n")
        result_text.insert(tk.END, "-" * 55 + "\n")

    warnings = check_drug_interactions(recommendations)

    if warnings:

        result_text.insert(
            tk.END,
            "\n⚠ Drug Interaction Warnings\n\n"
        )

        for warning in warnings:

            result_text.insert(
                tk.END,
                f"{warning['Drug1']} + {warning['Drug2']}\n"
            )

            result_text.insert(
                tk.END,
                f"Warning : {warning['Warning']}\n"
            )

            result_text.insert(
                tk.END,
                "-" * 55 + "\n"
            )


def run_collaborative():

    result_text.delete("1.0", tk.END)

    patient_id = patient_entry.get().strip()

    if not patient_id:
        result_text.insert(tk.END, "Please enter Patient ID.")
        return

    recommendations = recommend_collaborative(patient_id)

    result_text.insert(
        tk.END,
        "========== Collaborative Recommendations ==========\n\n"
    )

    for i, rec in enumerate(recommendations, start=1):

        result_text.insert(tk.END, f"Recommendation #{i}\n")
        result_text.insert(tk.END, f"Drug       : {rec['Drug']}\n")
        result_text.insert(tk.END, f"Confidence : {rec['Confidence']}%\n")
        result_text.insert(tk.END, f"Reason     : {rec['Reason']}\n")
        result_text.insert(tk.END, "-" * 55 + "\n")


def run_hybrid():

    result_text.delete("1.0", tk.END)

    symptoms = symptom_entry.get().strip()
    patient_id = patient_entry.get().strip()

    if not symptoms:
        result_text.insert(tk.END, "Please enter symptoms.")
        return

    if not patient_id:
        result_text.insert(tk.END, "Please enter Patient ID.")
        return

    recommendations = recommend_hybrid(symptoms, patient_id)

    result_text.insert(
        tk.END,
        "========== Hybrid Recommendations ==========\n\n"
    )

    for i, rec in enumerate(recommendations, start=1):

        result_text.insert(tk.END, f"Recommendation #{i}\n")
        result_text.insert(tk.END, f"Drug       : {rec['Drug']}\n")
        result_text.insert(tk.END, f"Confidence : {round(rec['Confidence'],2)}%\n")
        result_text.insert(tk.END, f"Reason     : {rec['Reason']}\n")
        result_text.insert(tk.END, "-" * 55 + "\n")

    warnings = check_drug_interactions(recommendations)

    if warnings:

        result_text.insert(
            tk.END,
            "\n⚠ Drug Interaction Warnings\n\n"
        )

        for warning in warnings:

            result_text.insert(
                tk.END,
                f"{warning['Drug1']} + {warning['Drug2']}\n"
            )

            result_text.insert(
                tk.END,
                f"Warning : {warning['Warning']}\n"
            )

            result_text.insert(
                tk.END,
                "-" * 55 + "\n"
            )


def clear_results():

    symptom_entry.delete(0, tk.END)
    patient_entry.delete(0, tk.END)
    result_text.delete("1.0", tk.END)

# ==========================================
# Buttons
# ==========================================

button_frame = ttk.Frame(root)
button_frame.pack(pady=10)

content_button = ttk.Button(
    button_frame,
    text="Content-Based",
    command=run_content_based,
    width=20
)
content_button.grid(row=0, column=0, padx=5)

collaborative_button = ttk.Button(
    button_frame,
    text="Collaborative",
    command=run_collaborative,
    width=20
)
collaborative_button.grid(row=0, column=1, padx=5)

hybrid_button = ttk.Button(
    button_frame,
    text="Hybrid",
    command=run_hybrid,
    width=20
)
hybrid_button.grid(row=0, column=2, padx=5)

clear_button = ttk.Button(
    root,
    text="Clear",
    command=clear_results,
    width=20
)
clear_button.pack(pady=8)

# ==========================================
# Run Application
# ==========================================

root.mainloop()