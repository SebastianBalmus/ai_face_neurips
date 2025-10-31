import collections

prediction_files = [
    "submitted_scores_400291.txt",
    "submitted_scores_398021.txt",
    "submitted_scores_387005.txt",
]

votes_dict = collections.defaultdict(list)

print(f"Reading {len(prediction_files)} prediction files...")

for file_name in prediction_files:
    try:
        with open(file_name, "r") as f:
            for line in f:
                try:
                    parts = line.strip().split("\t")
                    if len(parts) == 2:
                        image_path, score_str = parts
                        score = float(score_str)
                        if score >= 0.5:
                            score = 1.0
                        else:
                            score = 0.0
                        votes_dict[image_path].append(score)
                except (ValueError, IndexError):
                    print(
                        f"Warning: Skipping malformed line in {file_name}: {line.strip()}"
                    )
    except FileNotFoundError:
        print(f"Warning: File not found '{file_name}'. Skipping.")
    except Exception as e:
        print(f"Error reading {file_name}: {e}")

print("Finished aggregating votes.")

final_predictions = {}
output_filename = "submitted_scores_ensemble.txt"

with open(output_filename, "w") as out_f:
    print(f"Calculating majority vote and saving to {output_filename}...")

    for image_path, votes in votes_dict.items():
        num_votes = len(votes)
        if num_votes == 0:
            continue

        positive_votes = sum(votes)

        majority_vote = 1.0 if positive_votes > (num_votes / 2) else 0.0

        final_predictions[image_path] = majority_vote
        out_f.write(f"{image_path}\t{majority_vote}\n")

print(f"Done. Ensemble predictions saved to {output_filename}.")
print(f"Total images processed: {len(final_predictions)}")
