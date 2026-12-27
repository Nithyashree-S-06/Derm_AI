import numpy as np
from pathlib import Path

# Search for the file from the project root
files = list(Path(".").rglob("train_features.npz"))

print("Files found:", files)

if files:
    file_path = files[0]

    data = np.load(file_path)

    print("\nAvailable arrays:", data.files)

    for name in data.files:
        arr = data[name]

        print("\nArray:", name)
        print("Shape:", arr.shape)
        print("Data type:", arr.dtype)
        print("First 5 values:")
        print(arr[:5])

else:
    print("train_features.npz not found!")