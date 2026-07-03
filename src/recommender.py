from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import drug_df, interaction_df, interaction_warning_df

# ==========================================
# Prepare Data for Content-Based Filtering
# ==========================================

# Combine symptoms and disease into one column
drug_df["combined"] = drug_df["Symptoms"] + " " + drug_df["Disease"]

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical vectors
symptom_matrix = vectorizer.fit_transform(drug_df["combined"])


# ==========================================
# Content-Based Recommendation Function
# ==========================================

def recommend_content(symptoms, top_n=3):
    """
    Recommend drugs based on user symptoms using Content-Based Filtering.
    """

    # Convert user symptoms into TF-IDF vector
    query_vector = vectorizer.transform([symptoms])

    # Calculate similarity between user symptoms and all diseases
    similarity = cosine_similarity(query_vector, symptom_matrix).flatten()

    # Get top matching records
    top_indices = similarity.argsort()[-top_n:][::-1]

    recommendations = []

    for idx in top_indices:

        confidence = round(similarity[idx] * 100, 2)

        drug = drug_df.iloc[idx]["Drug_Name"]
        disease = drug_df.iloc[idx]["Disease"]

        reason = (
            f"{drug} is recommended because your symptoms closely "
            f"match the symptoms associated with {disease}."
        )

        recommendations.append({
            "Drug": drug,
            "Disease": disease,
            "Confidence": confidence,
            "Reason": reason
        })

    return recommendations


# ==========================================
# Drug Interaction Checker
# ==========================================

def check_drug_interactions(recommendations):
    """
    Check whether any recommended drugs have known interactions.
    """

    warnings = []

    # Extract drug names from recommendations
    recommended_drugs = [drug["Drug"] for drug in recommendations]

    # Compare every pair of recommended drugs
    for i in range(len(recommended_drugs)):
        for j in range(i + 1, len(recommended_drugs)):

            drug1 = recommended_drugs[i]
            drug2 = recommended_drugs[j]

            # Search interaction dataset
            interaction = interaction_warning_df[
                (
                    (interaction_warning_df["Drug1"] == drug1)
                    & (interaction_warning_df["Drug2"] == drug2)
                )
                |
                (
                    (interaction_warning_df["Drug1"] == drug2)
                    & (interaction_warning_df["Drug2"] == drug1)
                )
            ]

            # If interaction found, save warning
            if not interaction.empty:

                warnings.append({
                    "Drug1": drug1,
                    "Drug2": drug2,
                    "Warning": interaction.iloc[0]["Warning"]
                })

    return warnings
# ==========================================
# Collaborative Recommendation Function
# ==========================================

def recommend_collaborative(patient_id, top_n=3):
    """
    Recommend drugs based on patient's previous medication history.
    """

    # Drugs already taken by the patient
    patient_history = interaction_df[
        interaction_df["Patient_ID"] == patient_id
    ]["Drug_Name"].tolist()

    # If patient not found
    if not patient_history:
        return [{
            "Drug": "No Recommendation",
            "Confidence": 0,
            "Reason": f"No medication history found for Patient ID '{patient_id}'."
        }]

    recommendations = []

    # Recommend drugs not already taken
    for drug in drug_df["Drug_Name"].unique():

        if drug not in patient_history:

            recommendations.append({

                "Drug": drug,

                "Confidence": 75,

                "Reason": f"{drug} is suggested because patients with similar histories may also receive this medication."

            })

    return recommendations[:top_n]
# ==========================================
# Hybrid Recommendation Function
# ==========================================

def recommend_hybrid(symptoms, patient_id, top_n=3):
    """
    Combine Content-Based and Collaborative recommendations.
    """

    # Get recommendations from both methods
    content_recommendations = recommend_content(symptoms, top_n)
    collaborative_recommendations = recommend_collaborative(patient_id, top_n)

    combined = {}

    # Add content-based recommendations
    for rec in content_recommendations:
        combined[rec["Drug"]] = {
            "Drug": rec["Drug"],
            "Confidence": rec["Confidence"],
            "Reason": "Recommended using Content-Based Filtering."
        }

    # Merge collaborative recommendations
    for rec in collaborative_recommendations:

        if rec["Drug"] in combined:

            # Calculate weighted average confidence
            content_confidence = combined[rec["Drug"]]["Confidence"]
            collaborative_confidence = rec["Confidence"]

            hybrid_confidence = round(
                (content_confidence * 0.7) +
                (collaborative_confidence * 0.3),
                2
            )

            combined[rec["Drug"]]["Confidence"] = hybrid_confidence

            combined[rec["Drug"]]["Reason"] = (
                "Recommended using both Content-Based and Collaborative Filtering."
            )

        else:

            combined[rec["Drug"]] = {
                "Drug": rec["Drug"],
                "Confidence": round(rec["Confidence"] * 0.3, 2),
                "Reason": "Recommended using Collaborative Filtering."
            }

    # Sort recommendations by confidence
    final_recommendations = sorted(
        combined.values(),
        key=lambda x: x["Confidence"],
        reverse=True
    )

    return final_recommendations[:top_n]