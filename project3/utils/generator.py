import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


class Generator:
    def __init__(self, model_name: str, device: str, 
                max_new_tokens: int = 5, use_bf16: bool = True, adapter_path: str | None = None):
        
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.adapter_path = adapter_path
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16 and self.device == "cuda", adapter_path=adapter_path
        )
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str):
        kwargs = {}
        if use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16

        if model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif model_name == "qwen-1.5b-instruct":
            mid = "Qwen/Qwen2.5-1.5B-Instruct"
        else:
            raise ValueError(f"Model {model_name} not found")

        if adapter_path is not None:
            base_model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
            model = PeftModel.from_pretrained(base_model, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: tuple, instruction: str) -> list:
        sentence1, sentence2 = question
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Sentence 1: {sentence1}\nSentence 2: {sentence2}\nAnswer:"},
        ]
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        if isinstance(t, dict):
            t = t["input_ids"]
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        return t

    def _inputs(self, question: str, instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

    def _batch_inputs(self, questions: list, instruction: str):
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str, instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                **self._gen_kw(),
            )
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(self, question: str, instruction: str, num_return_sequences: int = 1, seed: int = 42, 
                         temperature: float = 1.0, top_p: float = 1.0):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        torch.manual_seed(seed)
        set_seed(seed)

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs, input_ids.shape[-1]
        )
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped


    def predict_symmetric_batch(self, questions: list, instruction: str):
        # Orig and swapped sentence pairs
        swapped_questions = [(s2, s1) for s1, s2 in questions]

        # !! Could be problematic if the token matching doesn't match:
        a_ids = self.tokenizer.encode("A", add_special_tokens=False)
        b_ids = self.tokenizer.encode("B", add_special_tokens=False)

        a_id = a_ids[0]
        b_id = b_ids[0]

        def get_probabilities(pairs):
            input_ids, attention_mask = self._batch_inputs(pairs, instruction)

            with torch.inference_mode():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                # Next token logits at the end of the prompt
                logits = outputs.logits[:, -1, :]

                label_logits = logits[:, [a_id, b_id]].float()
                probabilities = torch.softmax(label_logits, dim=-1)

                return probabilities[:, 1]

        # Predictions for both sentence orders
        p_original = get_probabilities(questions)
        p_swapped = get_probabilities(swapped_questions)

        # Symmetric
        p_symmetric = (p_original + p_swapped) / 2

        predictions = (p_symmetric >= 0.5).long()

        return (predictions.cpu().tolist(), p_symmetric.cpu().tolist())



def parse_generated_string(generated_string: str) -> int:
    answer = generated_string.strip().upper()

    if answer in {"A", "A.", "A,", "A:"}:
        return 0
    if answer in {"B", "B.", "B,", "B:"}:
        return 1
    return -1
