from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="nvidia/TechQA-RAG-Eval",
    repo_type="dataset",
    filename="train.json",
    local_dir="data/raw/techqa",
)
print("Saved to:", path)
