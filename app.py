import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "anfal2004/qwen-mbpp-grpo"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    return tokenizer, model

st.title("MBPP Python Code Generator")
problem = st.text_area("Enter your Python problem:")

if st.button("Generate Code"):
    if problem.strip():
        tokenizer, model = load_model()
        messages = [
            {"role": "system", "content": "Return only executable Python code."},
            {"role": "user", "content": problem}
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=256,
                do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        answer = outputs[0][inputs["input_ids"].shape[1]:]
        st.code(tokenizer.decode(answer, skip_special_tokens=True), language="python")
    else:
        st.warning("Please enter a problem.")
