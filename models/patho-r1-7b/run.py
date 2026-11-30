import os
import re

import torch
from cog import BaseModel, BaseRunner, Input, Path
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

WEIGHTS_DIR = "/weights"

COT_SUFFIX = (
    "\n\nYou are a pathology expert, your task is to think step by step. "
    "Return the answer at the end of the response. "
    "Use the following format:\n"
    "<think> Your step-by-step reasoning </think>\n"
    "<answer> Your final answer </answer>"
)

COD_SUFFIX = (
    "\n\nYou are a pathology expert, your task is to think step by step, "
    "but only keep a minimum draft for each thinking step, with 5 words at most. "
    "Return the answer at the end of the response after a separator. "
    "Use the following format:\n"
    "<think> Your step-by-step reasoning </think>\n"
    "<answer> Your final answer </answer>"
)


class Output(BaseModel):
    response: str
    thinking: str
    answer: str


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


class Runner(BaseRunner):
    def setup(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            WEIGHTS_DIR,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            WEIGHTS_DIR, local_files_only=True
        )

    def run(
        self,
        image: Path = Input(description="Pathology / histology image"),
        prompt: str = Input(
            description="Clinical or pathology question about the image",
            default="Based on this histology image, describe the key morphological findings and likely diagnosis.",
        ),
        reasoning_mode: str = Input(
            description="Reasoning prompt format",
            choices=["cot", "cod", "raw"],
            default="cot",
        ),
        max_new_tokens: int = Input(
            description="Maximum number of tokens to generate",
            default=1024,
            ge=32,
            le=4096,
        ),
        temperature: float = Input(
            description="Sampling temperature (0 for greedy decoding)",
            default=0.2,
            ge=0.0,
            le=2.0,
        ),
        top_p: float = Input(
            description="Nucleus sampling top-p",
            default=0.9,
            ge=0.05,
            le=1.0,
        ),
    ) -> Output:
        full_prompt = prompt.strip()
        if reasoning_mode == "cot":
            full_prompt += COT_SUFFIX
        elif reasoning_mode == "cod":
            full_prompt += COD_SUFFIX

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{str(image)}"},
                    {"type": "text", "text": full_prompt},
                ],
            }
        ]

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")

        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            generated_ids = self.model.generate(**inputs, **gen_kwargs)

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        thinking = _extract_tag(response, "think")
        answer = _extract_tag(response, "answer") or response

        return Output(response=response, thinking=thinking, answer=answer)
