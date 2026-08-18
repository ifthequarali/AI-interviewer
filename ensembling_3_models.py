import pandas as pd
import os

# Define the base path to your files
base_path = r"C:\Users\Ryan Joseph Rajesh\OneDrive\Desktop\Fake or real Imposter Competition"

# Define the filenames of the three submission files
file1_name = "lstm_output.csv"
file2_name = "bert_crossen_testing_output.csv"
file3_name = "model_bert_crossen_output.csv"

# Construct full file paths
file1_path = os.path.join(base_path, file1_name)
file2_path = os.path.join(base_path, file2_name)
file3_path = os.path.join(base_path, file3_name)

# Load the three submission files into pandas DataFrames
print("Loading submission files...")
df1 = pd.read_csv(file1_path)
df2 = pd.read_csv(file2_path)
df3 = pd.read_csv(file3_path)
print("Files loaded successfully.")

# --- Ensure all DataFrames are sorted by 'id' for correct alignment ---
# This step is crucial to make sure you are combining predictions for the
# same article ID across all three models.
df1.sort_values("id", inplace=True)
df2.sort_values("id", inplace=True)
df3.sort_values("id", inplace=True)

# Define the weights for each model based on their performance
# The sum of these weights should be 1.0
# df2 (BERT with 0.678 acc) gets the highest weight
# df1 (LSTM with 0.63 acc) gets a medium weight
# df3 (BERT with 0.514 acc) gets the lowest weight
weights = [0.30, 0.50, 0.20]

# --- Perform the weighted voting ---
# We multiply each model's prediction by its weight and sum them up.
# The 'real_text_id' column contains the predictions (1 or 2).
print("Performing weighted voting...")
weighted_votes = (
    df1['real_text_id'] * weights[0] +
    df2['real_text_id'] * weights[1] +
    df3['real_text_id'] * weights[2]
)

# --- Finalize the predictions ---
# Round the weighted votes to the nearest integer (1 or 2) to get the final prediction.
final_preds = weighted_votes.round().astype(int)

# Create the final submission DataFrame
submission = pd.DataFrame({
    "id": df1["id"],
    "real_text_id": final_preds
})

# Save the final submission file to the specified path
output_file_path = os.path.join(base_path, "final_ensemble_submission.csv")
submission.to_csv(output_file_path, index=False)

print("\n🎉 Ensembling complete!")
print(f"✅ Final submission saved to: {output_file_path}")
print(f"The submission file contains {len(submission)} rows.")
