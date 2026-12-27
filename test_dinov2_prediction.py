# Test one clean test-set image with the saved DINOv2 model.
from pathlib import Path
import pandas as pd
from PIL import Image
from fusion.dinov2_predict import predict_image

project_dir = Path.home() / "Desktop" / "Code"
test_csv = project_dir / "preprocessed_data" / "dinov2_test_clean.csv"

df = pd.read_csv(test_csv)
sample = df.iloc[0]
 
with Image.open(sample["image_path"]) as image:
    result = predict_image(image.copy())

print("Actual class:", sample["label"])
print("Predicted class:", result["prediction"])
print("Softmax score:", f'{result["confidence"]:.2%}')