import asyncio
import time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_PATH = "/app/app/onnx_model"


class RubertEmbedderBatching:

    def __init__(self, max_batch_size=32, timeout_ms=5):

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            local_files_only=True
        )

        self.session = ort.InferenceSession(
            f"{MODEL_PATH}/model.onnx",
            providers=["CPUExecutionProvider"]
        )

        self.max_batch_size = max_batch_size
        self.timeout = timeout_ms / 1000

        self.queue = asyncio.Queue()

        asyncio.create_task(self._worker())

    async def encode(self, texts):

        loop = asyncio.get_event_loop()
        future = loop.create_future()

        await self.queue.put((texts, future))

        return await future

    def _run_model(self, texts):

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

    async def _worker(self):

        while True:

            texts_batch = []
            futures = []

            texts, future = await self.queue.get()

            texts_batch.extend(texts)
            futures.append((future, len(texts)))

            start = time.time()

            while len(texts_batch) < self.max_batch_size:

                remaining = self.timeout - (time.time() - start)

                if remaining <= 0:
                    break

                try:

                    texts, future = await asyncio.wait_for(
                        self.queue.get(),
                        remaining
                    )

                    texts_batch.extend(texts)
                    futures.append((future, len(texts)))

                except asyncio.TimeoutError:
                    break

            embeddings = self._run_model(texts_batch)

            idx = 0

            for future, size in futures:

                future.set_result(embeddings[idx:idx + size])

                idx += sizea

