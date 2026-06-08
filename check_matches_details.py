import csv
from pathlib import Path

csv_path = Path("/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross/outputs_best/retrieval_results_proto_three_var/proto4_pool234_eval15/ranked_results.csv")

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    print("Rank | Query Subject | Query View | Query Age | Query BMI | Retrieved Subject | Retrieved View | Retrieved Age | Retrieved BMI | Is Match | Sim")
    print("-" * 120)
    for row in reader:
        q_sub = row["query_subject"]
        q_view = row["query_view"]
        q_age = row["query_age"]
        q_bmi = row["query_bmi"]
        
        if q_sub == "77" and q_view == "frontal" and q_age == "age_45" and q_bmi == "bmi_minus10":
            print(f"{row['rank']:<4} | {row['query_subject']:<13} | {row['query_view']:<10} | {row['query_age']:<9} | {row['query_bmi']:<13} | {row['retrieved_subject']:<17} | {row['retrieved_view']:<14} | {row['retrieved_age']:<13} | {row['retrieved_bmi']:<13} | {row['is_match']:<8} | {row['similarity']}")
