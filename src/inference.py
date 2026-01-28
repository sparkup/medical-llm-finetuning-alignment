"""
Module inference.py — provides a simple inference interface for SFT/DPO models.
The MedicalLLM class encapsulates tokenization, generation, and decoding.
"""

# -----------------------------------------------------------------------------
# Class MedicalLLM
# -----------------------------------------------------------------------------
class MedicalLLM:
    def __init__(self, model, tokenizer):
        self.model = model.eval()          # IMPORTANT
        self.tokenizer = tokenizer

        # Fix padding if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def predict(
        self,
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.1,
        do_sample=True,
        use_chat_template=False
    ):
        """
        Generates text from a prompt (or a chat message).
        """

        # Apply chat template if needed
        if use_chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.model.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        # Extract only the generated text (not the prompt)
        generated = output[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(generated, skip_special_tokens=True)