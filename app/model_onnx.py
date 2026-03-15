import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_PATH = "/app/app/onnx_model"


class RubertEmbedderONNX:

    def __init__(self):

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

        self.session = ort.InferenceSession(
            f"{MODEL_PATH}/model.onnx",
            providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="np"
        )

        ort_inputs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "token_type_ids": inputs["token_type_ids"],
        }

        outputs = self.session.run(None, ort_inputs)

        embeddings = outputs[0]

        mask = inputs["attention_mask"][..., None]

        embeddings = (embeddings * mask).sum(axis=1) / mask.sum(axis=1)

        return embeddings

