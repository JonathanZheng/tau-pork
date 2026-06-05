import glob
import re

gemini_means = []
new_means = []

for s in range(50):
    with open(f"logs/validation/gemini_seed_{s}.txt", "r") as f:
        content = f.read()
        match = re.search(r"our agent \(.*?\):.*?mean/ep=\s*([\d.]+)", content)
        if match:
            gemini_means.append(float(match.group(1)))
            
    with open(f"logs/validation/new_seed_{s}.txt", "r") as f:
        content = f.read()
        match = re.search(r"our agent \(\s*new\):.*?mean/ep=\s*([\d.]+)", content)
        if match:
            new_means.append(float(match.group(1)))

print("--- 150-EPISODE VALIDATION RESULTS ---")
print("Seed | Gemini | New ")
print("-----------------------")
for s in range(50):
    g = gemini_means[s] if s < len(gemini_means) else 0
    n = new_means[s] if s < len(new_means) else 0
    diff = g - n
    print(f"  {s}  | {g:6.1f} | {n:6.1f}  (diff: {diff:+.1f})")

avg_g = sum(gemini_means) / len(gemini_means) if gemini_means else 0
avg_n = sum(new_means) / len(new_means) if new_means else 0
avg_diff = avg_g - avg_n
pct = (avg_diff / avg_n * 100) if avg_n > 0 else 0

print("-----------------------")
print(f"AVG  | {avg_g:6.1f} | {avg_n:6.1f}")
print(f"\nOverall Improvement: +{avg_diff:.1f} per episode (+{pct:.1f}%)")
