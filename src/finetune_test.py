from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="models/qwen-finetuned",
    tokenizer="models/qwen-finetuned"
)

prompt = "<|user|>\nTell me about the movie Inception\n<|assistant|>"

result = pipe(prompt, max_new_tokens=100)

print("\n===== FINE-TUNED MODEL OUTPUT =====\n")
print(result[0]["generated_text"])