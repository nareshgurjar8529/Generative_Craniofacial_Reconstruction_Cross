import csv
from pathlib import Path
from collections import defaultdict

csv_path = Path("/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross/outputs_best/retrieval_results_proto_three_var/proto4_pool234_eval15/ranked_results.csv")

if not csv_path.exists():
    print(f"File not found: {csv_path}")
    exit(1)

# Group by query details: (query_subject, query_view, query_age, query_bmi)
query_to_pos_count = defaultdict(int)

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        q_sub = row["query_subject"]
        q_view = row["query_view"]
        q_age = row["query_age"]
        q_bmi = row["query_bmi"]
        rank = int(row["rank"])
        is_match = row["is_match"].strip().lower() in ("true", "1", "yes")
        
        if rank <= 10:
            key = (q_sub, q_view, q_age, q_bmi)
            if is_match:
                query_to_pos_count[key] += 1

# Sort queries by positive count descending
sorted_queries = sorted(query_to_pos_count.items(), key=lambda x: x[1], reverse=True)

print("Top 10 queries in Protocol 4 with the most green borders in their top 10 retrieved images:")
for rank_idx, (key, count) in enumerate(sorted_queries[:10]):
    q_sub, q_view, q_age, q_bmi = key
    print(f"Rank {rank_idx+1}: Subject S_{q_sub} ({q_view}, age: {q_age}, bmi: {q_bmi}) -> {count} green borders")
