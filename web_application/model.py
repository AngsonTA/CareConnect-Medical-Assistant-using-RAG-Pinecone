import os
import torch
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import login


# --------------------------------------------------
# Hugging Face Login (SAFE)
# --------------------------------------------------
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
if HF_TOKEN:
    login(HF_TOKEN)


# --------------------------------------------------
# Embedding Model (Pinecone-compatible)
# --------------------------------------------------
class EmbeddingModel:
    def __init__(self, model_id="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Embedding model for Pinecone RAG.
        Output dimension: 384 (matches Pinecone index)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    def create_embeddings(self, texts):
        """
        Args:
            texts (list[str])

        Returns:
            list[list[float]]  → Pinecone-ready
        """
        if isinstance(texts, str):
            texts = [texts]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            model_output = self.model(**encoded)

        embeddings = self.mean_pooling(model_output, encoded["attention_mask"])
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().tolist()


# --------------------------------------------------
# LLM (OPTIONAL – Heavy Model)
# --------------------------------------------------
class LLM:
    """
    Optional LLM class.
    DO NOT auto-load in Streamlit unless you have GPU.
    """

    def __init__(self, model_id):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto"
        )

    def inference(self, prompt, max_new_tokens=150):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
