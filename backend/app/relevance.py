"""Local CLIP relevance screen for photos submitted for leaf diagnosis."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2] / "artifacts/relevance/clip"
REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
FILES = ["onnx/text_model_quantized.onnx", "onnx/vision_model_quantized.onnx", "tokenizer.json", "preprocessor_config.json"]
PLANT = (
    "a close-up photograph of a crop leaf", "a diseased leaf with spots or damaged plant tissue",
    "a healthy green plant leaf", "a rice, corn or wheat plant in a field",
    "a cotton, sugarcane or jute plant", "a crop plant with grains or fruit",
    "a photograph of an unfamiliar plant or flower", "a tree leaf against a plain background",
    "a garden vegetable or fruit growing on a plant", "a field of agricultural crops",
    "a dry brown plant leaf", "a close-up of an insect pest on a crop leaf",
)
OTHER = (
    "a photograph of a bicycle", "a motorcycle or motor scooter", "a car or truck",
    "a photograph of a cow or bull", "a farm animal standing in grass", "a dog or cat",
    "a wild animal or bird", "a person or group of people", "a building or street scene",
    "an indoor room with furniture", "a computer, phone or electronic device",
    "a photograph of a household object", "a plate of cooked food", "a toy or sports equipment",
    "a document, screenshot or printed text", "a boat, airplane or train",
    "a landscape of rocks, mountains, water or sky", "a piece of machinery or a hand tool",
)


class SubjectDetector:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all((ROOT / file).is_file() for file in FILES):
            raise ValueError("Install image relevance weights with python -m backend.app.relevance")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        def session(kind):
            return ort.InferenceSession(str(ROOT / f"onnx/{kind}_model_quantized.onnx"), options,
                                        providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        encoder = session("text")
        # Encode separately so padding cannot change the pooled text representation.
        vectors = []
        for prompt in (*PLANT, *OTHER):
            ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
            vectors.append(encoder.run(["text_embeds"], {"input_ids": ids})[0][0])
        vectors = np.stack(vectors)
        self.text = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vision = session("vision")
        config = json.loads((ROOT / "preprocessor_config.json").read_text())
        self.mean = np.array(config["image_mean"], dtype=np.float32)
        self.std = np.array(config["image_std"], dtype=np.float32)
        self.size = config["crop_size"]["width"]

    def encode(self, image):
        view = ImageOps.fit(image, (self.size, self.size), method=Image.Resampling.BICUBIC)
        pixels = (np.asarray(view, dtype=np.float32) / 255 - self.mean) / self.std
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        embedding = self.vision.run(["image_embeds"], {"pixel_values": tensor})[0][0]
        return embedding / np.linalg.norm(embedding)

    def classify(self, image):
        return self.classify_embedding(self.encode(image))

    def classify_embedding(self, embedding):
        scores = self.text @ embedding
        margin = float(scores[:len(PLANT)].max() - scores[len(PLANT):].max())
        if margin < -0.025:
            return "irrelevant"
        if margin < 0.01:
            return "withheld"
        return "plant"


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    snapshot_download("Xenova/clip-vit-base-patch32", revision=REVISION, allow_patterns=FILES, local_dir=ROOT)
