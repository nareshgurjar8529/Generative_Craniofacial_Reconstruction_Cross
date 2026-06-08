import csv
from pathlib import Path

base_dir = Path("/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross/outputs_best/retrieval_results_proto_three_var")
protocols = [
    "proto1_pool2196_eval125",
    "proto2_pool234_eval15",
    "proto3_pool234_eval15",
    "proto4_pool234_eval15"
]

selected_subjects = {"115", "116", "077", "120"}

for proto in protocols:
    csv_path = base_dir / proto / "ranked_results.csv"
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        continue
        
    print(f"\nAnalyzing {proto}:")
    query_matches = {}
    
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q_sub = row["query_subject"]
            q_view = row["query_view"]
            rank = int(row["rank"])
            is_match = row["is_match"].strip().lower() in ("true", "1", "yes")
            
            if q_sub in selected_subjects and rank <= 10:
                key = (q_sub, q_view)
                if key not in query_matches:
                    query_matches[key] = 0
                if is_match:
                    query_matches[key] += 1
                    
    total_matches = 0
    for key, count in sorted(query_matches.items()):
        print(f"  Query S_{key[0]} {key[1]:<7}: {count} green borders (top 10)")
        total_matches += count
    print(f"Total green borders for this protocol: {total_matches}")
