from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Use the exact Hugging Face repo identifier.
model_name = "Qwen/Qwen2-1.5B"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True
)

# Model inspection
print("Model config:", model.config)
print("Total parameters:", model.num_parameters())
print("Tokenizer vocab size:", tokenizer.vocab_size)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

prompt = "<|user|>\nTell me about the movie Inception\n<|assistant|>"

result = pipe(prompt, max_new_tokens=100)

print("\n===== BEFORE FINE-TUNING =====\n")
print(result[0]["generated_text"])