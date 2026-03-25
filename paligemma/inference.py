import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, PaliGemmaForConditionalGeneration


MODEL_ID = "google/paligemma-3b-mix-224"


class PaliGemmaInference:
    def __init__(self, prompt: str, max_new_tokens: int):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for PaliGemma inference")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")

        compute_dtype = torch.bfloat16
        if not torch.cuda.is_bf16_supported():
            compute_dtype = torch.float16

        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )

        self.device = torch.device("cuda:0")
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = PaliGemmaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            device_map={"": 0},
        )
        self.model.eval()

    def generate_text(self, image: np.ndarray) -> str:
        pil_image = Image.fromarray(image)
        inputs = self.processor(
            text=self.prompt,
            images=pil_image,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        prompt_length = inputs["input_ids"].shape[-1]
        new_tokens = generated[:, prompt_length:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return text.strip()
