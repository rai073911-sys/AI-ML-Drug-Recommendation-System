import pandas as pd
import os

# Get the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
drug_data_path = os.path.join(BASE_DIR, "dataset", "drug_data.csv")
interaction_data_path = os.path.join(BASE_DIR, "dataset", "interaction_data.csv")
interaction_warning_path = os.path.join(BASE_DIR, "dataset", "drug_interactions.csv")

# Load datasets
drug_df = pd.read_csv(drug_data_path)
interaction_df = pd.read_csv(interaction_data_path)
interaction_warning_df = pd.read_csv(interaction_warning_path)