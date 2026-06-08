import json
import csv
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

# Setup paths
PROJECT_ROOT = Path("/run/user/1000/gvfs/sftp:host=172.18.40.137/DATA/Naresh_37/update_cross")
TEST_JSON = PROJECT_ROOT / "data" / "splits" / "test.json"
if not TEST_JSON.exists():
    TEST_JSON = PROJECT_ROOT / "data" / "no_hair_split_data" / "test.json"

with open(TEST_JSON, "r") as f:
    test_entries = [json.loads(line) for line in f if line.strip()]

def parse_metadata(path_or_name):
    name = Path(path_or_name).name
    parts = name.split('_')
    # S_XXX -> XXX
    sub = parts[1]
    view = parts[2]
    # Age
    if 'age' in parts:
        idx = parts.index('age')
        age = f"age_{parts[idx+1]}"
    else:
        age = "normal"
    # BMI
    if 'bmi' in parts:
        idx = parts.index('bmi')
        bmi = f"bmi_{parts[idx+1]}"
    else:
        bmi = "normal"
    return sub, view, age, bmi

def select_best_8_queries(all_queries, query_ranks, query_sims):
    condition_groups = defaultdict(list)
    for idx, q in enumerate(all_queries):
        sub, view, age, bmi = parse_metadata(q["filename"])
        condition = (view, age, bmi)
        condition_groups[condition].append({
            "record": q,
            "index": idx,
            "subject_id": sub,
            "view": view,
            "age": age,
            "bmi": bmi,
            "rank": query_ranks[idx],
            "sim": query_sims[idx],
            "condition": condition,
        })

    condition_representatives = []
    for condition, members in condition_groups.items():
        sorted_ranks = sorted(m["rank"] for m in members)
        median_rank = sorted_ranks[len(sorted_ranks) // 2]
        best = min(members, key=lambda x: (abs(x["rank"] - median_rank), -x["sim"]))
        condition_representatives.append(best)

    age_order = {"normal": 0, "age_45": 1, "age_65": 2, "unknown": 3}
    bmi_order = {"bmi_normal": 0, "bmi_plus10": 1, "bmi_minus10": 2, "unknown": 3}
    condition_representatives.sort(key=lambda x: (
        0 if x["view"] == "frontal" else 1,
        age_order.get(x["age"], 3),
        bmi_order.get(x["bmi"], 3),
    ))

    frontal_reps = [x for x in condition_representatives if x["view"] == "frontal"]
    lateral_reps = [x for x in condition_representatives if x["view"] == "lateral"]

    def fill_to_4(selected, all_queries, query_ranks, query_sims, view_filter):
        if len(selected) >= 4:
            return selected[:4]

        used_indices = {x["index"] for x in selected}
        candidates = []
        for idx, q in enumerate(all_queries):
            _, view, _, _ = parse_metadata(q["filename"])
            if view == view_filter and idx not in used_indices:
                candidates.append({
                    "record": q,
                    "index": idx,
                    "subject_id": parse_metadata(q["filename"])[0],
                    "view": view,
                    "age": parse_metadata(q["filename"])[2],
                    "bmi": parse_metadata(q["filename"])[3],
                    "rank": query_ranks[idx],
                    "sim": query_sims[idx],
                })

        if candidates:
            all_ranks = sorted(c["rank"] for c in candidates)
            overall_median = all_ranks[len(all_ranks) // 2]
            candidates.sort(key=lambda x: (abs(x["rank"] - overall_median), -x["sim"]))

        needed = 4 - len(selected)
        return selected + candidates[:needed]

    frontal_selected = fill_to_4(frontal_reps, all_queries, query_ranks, query_sims, "frontal")
    lateral_selected = fill_to_4(lateral_reps, all_queries, query_ranks, query_sims, "lateral")

    return frontal_selected + lateral_selected

# Analyze protocol folders
protocols = [
    "proto1_pool2196_eval125",
    "proto2_pool234_eval15",
    "proto3_pool234_eval15",
    "proto4_pool234_eval15"
]

base_dir = PROJECT_ROOT / "outputs_best" / "retrieval_results_proto_three_var"

for proto in protocols:
    csv_path = base_dir / proto / "ranked_results.csv"
    if not csv_path.exists():
        continue
        
    print(f"\n--- Protocol: {proto} ---")
    
    # We need to load ranks and sims for all queries
    # In ranked_results.csv, rows are sorted by query_idx and rank
    # Let's read all query rankings
    query_ranks_dict = defaultdict(list)
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q_idx = int(row["query_idx"]) - 1
            query_ranks_dict[q_idx].append(row)
            
    # Reconstruct query list
    all_queries = []
    for q_idx in sorted(query_ranks_dict.keys()):
        rows = query_ranks_dict[q_idx]
        # Find first rank
        first_rank = next(r for r in rows if int(r["rank"]) == 1)
        # Create record
        filename = f"subject_{first_rank['query_subject']}_{first_rank['query_view']}_age_{first_rank['query_age']}_bmi_{first_rank['query_bmi']}"
        all_queries.append({"filename": filename, "target": filename})
        
    # Get ranks and sims for VggFace (which is the default best backbone)
    # But wait, ranked_results.csv only has results for the BEST backbone, which was evaluated!
    # Let's extract the ranks of the positive match (is_match = True)
    query_best_ranks = {}
    query_best_sims = {}
    
    for q_idx, rows in query_ranks_dict.items():
        # Find the rank of the first positive match
        pos_rows = [r for r in rows if r["is_match"].strip().lower() in ("true", "1", "yes")]
        if pos_rows:
            best_pos_rank = min(int(r["rank"]) - 1 for r in pos_rows)
            best_pos_sim = float(next(r for r in pos_rows if int(r["rank"]) - 1 == best_pos_rank)["similarity"])
        else:
            best_pos_rank = len(rows)
            best_pos_sim = 0.0
        query_best_ranks[q_idx] = best_pos_rank
        query_best_sims[q_idx] = best_pos_sim
        
    # Select the 8 queries
    selected = select_best_8_queries(all_queries, query_best_ranks, query_best_sims)
    
    # Count the number of positive matches (green borders) in top 10 for these 8 queries
    total_grid_matches = 0
    for idx, sel_q in enumerate(selected):
        q_idx = sel_q["index"]
        rows = query_ranks_dict[q_idx]
        # Count is_match in top 10
        pos_in_top10 = sum(1 for r in rows if int(r["rank"]) <= 10 and r["is_match"].strip().lower() in ("true", "1", "yes"))
        print(f"  Row {idx+1} (S_{sel_q['subject_id']} {sel_q['view']}): {pos_in_top10} green borders")
        total_grid_matches += pos_in_top10
        
    print(f"Total green borders in the 8x11 grid: {total_grid_matches}")
