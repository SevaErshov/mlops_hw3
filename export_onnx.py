from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForFeatureExtraction

MODEL_NAME = "sergeyzh/rubert-mini-frida"
SAVE_PATH = "app/onnx_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = ORTModelForFeatureExtraction.from_pretrained(
    MODEL_NAME,
    export=True
)

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("ONNX model exported")
