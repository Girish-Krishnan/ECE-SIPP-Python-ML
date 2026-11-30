"""A local LLM, only if you already downloaded a small GGUF.

TheBloke quants are old. A maintained tiny instruct GGUF is on the order of
0.7 GB, for example a TinyLlama or a current small instruct model from
https://huggingface.co/models?library=gguf&sort=trending
This script does not download it. Without the file, it prints a prompt template
and exits 0.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from sippkit.cli import script_home

TEMPLATE = (
    "You are helping an ECE student plan a project.\n"
    "Do not invent measurements. Ask them which plot would convince a reader.\n"
    "Student goal: {goal}\n"
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="")
    parser.add_argument("--goal", default="balance a cart-pole after the pole mass changes")
    args = parser.parse_args()
    home = script_home(__file__)
    model = Path(args.model) if args.model else home / "model.gguf"
    print(TEMPLATE.format(goal=args.goal))
    if not model.exists():
        print("No GGUF at", model)
        print("Pass --model path/to/model.gguf after you download one. Nothing was sent to an API.")
        return
    from llama_cpp import Llama
    llm = Llama(model_path=str(model), n_ctx=1024, verbose=False)
    result = llm.create_chat_completion(
        messages=[{"role": "user", "content": TEMPLATE.format(goal=args.goal)}],
        max_tokens=80,
    )
    print(result["choices"][0]["message"]["content"])

if __name__ == "__main__":
    main()
