import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from utils.constants import MODEL_CHECKPOINTS
from utils.prompting import build_prompt


class Generator:
    def __init__(self, model_name: str, device: str, 
                max_new_tokens: int = 5, use_bf16: bool = True, adapter_path: str | None = None):
        
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.demonstrations: list[tuple[str, str, int]] | None = None
        self.adapter_path = adapter_path
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16 and self.device == "cuda", adapter_path=adapter_path
        )
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str | None) -> tuple:
        kwargs = {}
        if use_bf16 and torch.cuda.is_available():
            kwargs["dtype"] = torch.bfloat16

        if model_name not in MODEL_CHECKPOINTS:
            msg = f"Model {model_name} not found"
            raise ValueError(msg)

        mid = MODEL_CHECKPOINTS[model_name]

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

    def _prompt_ids(
        self, question: tuple[str, str], instruction: str
    ) -> list[int]:
        sentence1, sentence2 = question
        messages = build_prompt(
            sentence1,
            sentence2,
            system_prompt=instruction,
            demonstrations=self.demonstrations,
        )
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
    # def _inputs(self, question: str, instruction: str) -> torch.Tensor:
    #     return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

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

    def _gen_kw(self) -> dict:
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int) -> tuple:
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str, instruction: str) -> tuple:
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(
            questions, instruction
        )

        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                return_dict_in_generate=True,
                output_logits=True,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs.sequences, input_ids.shape[-1]
        )

        # Raw logits for the first generated token
        logits = outputs.logits[0].float()

        # Token IDs corresponding to the two labels
        no_ids = self.tokenizer.encode("No", add_special_tokens=False)
        yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)

        assert len(no_ids) == len(yes_ids) == 1

        no_id = no_ids[0]
        yes_id = yes_ids[0]

        # Shape: (batch_size, 2)
        label_logits = logits[:, [no_id, yes_id]]

        # Probabilities over the entire vocabulary
        token_probs = torch.softmax(logits, dim=-1)
        label_probs = token_probs[:, [no_id, yes_id]]

        # Probabilities normalized over No and Yes only
        binary_probs = torch.softmax(label_logits, dim=-1)

        return (
            generated_tokens,
            generated_strings,
            label_logits.cpu().tolist(),
            label_probs.cpu().tolist(),
            binary_probs.cpu().tolist(),
        )

    def generate_samples(self, question: str, instruction: str, num_return_sequences: int = 1, seed: int = 42, 
                         temperature: float = 1.0, top_p: float = 1.0) -> tuple:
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
    ) -> tuple:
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

    if answer in {"A", "A.", "A,", "A:", "(A)", "NO"}:
        return 0
    if answer in {"B", "B.", "B,", "B:", "(B)", "YES"}:
        return 1
    raise ValueError(repr(generated_string))
    return -1
