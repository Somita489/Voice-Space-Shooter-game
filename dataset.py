from datasets import load_dataset
import soundfile as sf
import numpy as np
import os

TARGET_KEYWORDS = ["left", "right", "go"]   
MAX_SAMPLES = 3000
MAX_UNKNOWN = 2000
OUTPUT_DIR = "./target_speech_data"
rng = np.random.default_rng(42)

for label in TARGET_KEYWORDS + ["unknown"]:
    os.makedirs(os.path.join(OUTPUT_DIR, label), exist_ok=True)

print("Loading dataset (first run downloads ~2 GB, then it's cached)...")
ds = load_dataset("google/speech_commands", "v0.02", split="train")

label_names = ds.features["label"].names
print("Labels:", label_names)

# Reading only the label column does NOT decode any audio, so this is fast
labels = np.array(ds["label"])

target_ids = {label_names.index(w): w for w in TARGET_KEYWORDS}
silence_id = label_names.index("_silence_") if "_silence_" in label_names else -1

selected = []  # (dataset_index, category, word)

# Target words: random 100 of each
for lid, word in target_ids.items():
    idx = np.where(labels == lid)[0]
    chosen = rng.choice(idx, size=min(MAX_SAMPLES, len(idx)), replace=False)
    selected += [(int(i), word, word) for i in chosen]
    print(f"{word}: {len(idx)} available, taking {len(chosen)}")

# Unknown: random 100 from every other word (excluding silence)
unk_idx = np.where(~np.isin(labels, list(target_ids) + [silence_id]))[0]
chosen = rng.choice(unk_idx, size=min(MAX_UNKNOWN, len(unk_idx)), replace=False)
selected += [(int(i), "unknown", label_names[labels[i]]) for i in chosen]
print(f"unknown: {len(unk_idx)} available, taking {len(chosen)}")

# Save
counts = {}
for n, (i, category, word) in enumerate(selected, 1):
    sample = ds[i]
    audio = sample["audio"]["array"]
    sr = sample["audio"]["sampling_rate"]

    counts[category] = counts.get(category, 0) + 1
    filename = f"{word}_{counts[category]:04d}.wav"
    sf.write(os.path.join(OUTPUT_DIR, category, filename), audio, sr)

    if n % 50 == 0:
        print(f"Saved {n}/{len(selected)}")

print("Done. Counts:", counts)