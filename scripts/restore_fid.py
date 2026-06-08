with open("scripts/new_code.py", "r") as f:
    clean_lines = f.readlines()

# Add the filter back for the normal subset version
filtered_code = []
for line in clean_lines:
    if "    # Evaluating FULL DATASET (No filter applied)" in line:
        filtered_code.append("    # Filter only frontal and lateral age_normal normal.png images\n")
        filtered_code.append("    entries = [e for e in entries if \"frontal/age_normal/normal.png\" in e[\"target\"] or \"lateral/age_normal/normal.png\" in e[\"target\"]]\n")
    else:
        filtered_code.append(line)

# Comment it out
commented_code = []
for line in filtered_code:
    commented_code.append("# " + line if line != "\n" else "#\n")

# Build the final file
final_step5 = commented_code + ["\n# and this below one is for all the images that is the full dataset\n"] + clean_lines

with open("scripts/step5_evaluate.py", "w") as f:
    f.writelines(final_step5)
