import re

with open("scripts/new_code.py", "r") as f:
    text = f.read()

# 1. Remove import block
text = re.sub(r'try:\n\s+from torchmetrics\.image\.fid.*?TORCHMETRICS_AVAILABLE = False\n', '', text, flags=re.DOTALL)

# 2. Remove initialization
text = re.sub(r'\s+metric_fid = None\n\s+metric_is = None\n\s+if TORCHMETRICS_AVAILABLE:.*?skipped\."\)\n', '', text, flags=re.DOTALL)

# 3. Remove subset calculation
text = re.sub(r'\s+if metric_fid is not None and metric_is is not None.*?return sub', '\n        return sub', text, flags=re.DOTALL)

# 4. Remove from paper summary
text = re.sub(r'\s+if "FID" in quality:\n\s+f\.write\(.*?N/A\\n"\)\n\s+if "IS" in quality:\n\s+f\.write\(.*?N/A\\n"\)', '', text)

# 5. Remove from print summary
text = re.sub(r'\s+if "FID" in results\["overall"\]\["quality"\]:\n\s+print\(.*?p_q\(\'FID\'\)\)\)\n\s+if "IS" in results\["overall"\]\["quality"\]:\n\s+print\(.*?p_q\(\'IS\'\)\)\)', '', text)

with open("scripts/new_code_no_fid.py", "w") as f:
    f.write(text)
