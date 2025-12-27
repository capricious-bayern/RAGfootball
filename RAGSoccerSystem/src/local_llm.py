import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from src.config import MODEL_ID, MODEL_DIR, DEVICE

class LocalLLM:
    def __init__(self, model_id: str = MODEL_ID, model_dir: str = MODEL_DIR, device: str = DEVICE):
        # 本地大模型加载器：
        # - 优先使用 ModelScope 下载到 models/（国内速度通常更好）
        # - 下载失败则回退到 HuggingFace 直连/镜像（由 transformers 处理）
        # - torch_dtype="auto" + device_map="auto" 让模型自动分配到 GPU（RTX 4090）
        self.model_id = model_id
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        model_path = None
        try:
            from modelscope.hub.snapshot_download import snapshot_download
            model_path = snapshot_download(model_id, cache_dir=self.model_dir)
        except Exception:
            model_path = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    def generate(self, prompt: str, context: str = "") -> str:
        # 生成阶段输入由两部分组成：
        # - prompt：用户问题
        # - context：RAG 从图谱/向量召回拼出来的证据文本
        # 这里使用 tokenizer 的 chat template 来构造 Qwen 的对话格式
        system = "You are a helpful football expert."
        content = f"{prompt}\n\nContext:\n{context}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result
