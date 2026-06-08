import csv
from pathlib import Path

csv_path = Path("/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross/outputs_best/retrieval_results_proto_three_var/proto4_pool234_eval15/ranked_results.csv")

if not csv_path.exists():
    print(f"File not found: {csv_path}")
    exit(1)

# Group matches by query_idx
query_data = {}

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        q_idx = int(row["query_idx"])
        q_sub = row["query_subject"]
        q_view = row["query_view"]
        q_age = row["query_age"]
        q_bmi = row["query_bmi"]
        rank = int(row["rank"])
        is_match = row["is_match"].strip().lower() in ("true", "1", "yes")
        
        if q_idx not in query_data:
            query_data[q_idx] = {
                "subject": q_sub,
                "view": q_view,
                "age": q_age,
                "bmi": q_bmi,
                "match_count": 0
            }
            
        if rank <= 10 and is_match:
            query_data[q_idx]["match_count"] += 1

# Sort queries by match count descending
sorted_queries = sorted(query_data.items(), key=lambda x: x[1]["match_count"], reverse=True)

print("Top 10 individual query instances in Protocol 4 with the most green borders (max 3 allowed):")
for rank_idx, (q_idx, data) in enumerate(sorted_queries[:15]):
    print(f"Rank {rank_idx+1}: Query {q_idx} | Subject S_{data['subject']} ({data['view']}, age: {data['age']}, bmi: {data['bmi']}) -> {data['match_count']} green borders")
