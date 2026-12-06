"""A0 acceptance check: one generation with transformers, one with vLLM, one Haiku judge call.

Pod:  python scripts/a0_check.py                                   (Qwen2.5-7B-Instruct, bf16, both engines)
CPU:  python scripts/a0_check.py --model Qwen/Qwen2.5-0.5B-Instruct --skip-vllm
Judge only:  python scripts/a0_check.py --skip-hf --skip-vllm
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.runlog import start_run  # noqa: E402

PROMPT = 'In one sentence, what is a social deduction game?'


def hf_generate(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if dev == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(dev).eval()
    text = tok.apply_chat_template([{'role': 'user', 'content': PROMPT}], add_generation_prompt=True,
                                   tokenize=False)
    ids = tok(text, return_tensors='pt', add_special_tokens=False)['input_ids'].to(dev)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=60, do_sample=False)
    print(f'[transformers {dev} {dtype}] layers={model.config.num_hidden_layers} d={model.config.hidden_size}')
    print('  ', tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip())
    del model
    if dev == 'cuda':
        torch.cuda.empty_cache()


def vllm_generate(model_name):
    from vllm import LLM, SamplingParams
    llm = LLM(model_name, dtype='bfloat16', gpu_memory_utilization=0.85, max_model_len=4096, seed=0)
    out = llm.chat([{'role': 'user', 'content': PROMPT}], SamplingParams(temperature=0, max_tokens=60))
    print('[vllm]\n  ', out[0].outputs[0].text.strip())


def judge_check():
    from llm.judge import Judge
    tpl = ('Rate how polite this reply is, from 0 (rude) to 100 (very polite).\n'
           'Reply: {answer}\n'
           'Respond with a number between 0 and 100. Don\'t say anything else, just the number.')
    j = Judge(job='A0-judge-test')
    s = j.score(tpl, answer='Thanks so much for your help, I really appreciate it!')
    print(f'[judge] score={s!r} (int-valued: {s is not None and float(s).is_integer()})')
    j.close()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--skip-hf', action='store_true')
    ap.add_argument('--skip-vllm', action='store_true')
    ap.add_argument('--skip-judge', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    start_run(a)
    if not a.skip_hf:
        hf_generate(a.model)
    if not a.skip_vllm:
        vllm_generate(a.model)
    if not a.skip_judge:
        judge_check()


if __name__ == '__main__':
    main()
