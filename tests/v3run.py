import os, time, json, sys, statistics
from pathlib import Path

path = str(Path(os.environ["V3"]).resolve())
if not Path(path).is_dir():
    raise ValueError("V3 must point to a local checkpoint")
mode = sys.argv[1]
if mode not in ("graph", "nograph", "eager"):
    raise ValueError("Unknown execution mode")
from vllm import ModelRegistry

ModelRegistry.register_model("GeneratedLatent", "infergen.distributed:GeneratedLatent")


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(path)
    rows = [
        tok.encode(f"Synthetic sequence {i}. " * 1024, add_special_tokens=False)[:1024]
        for i in range(4)
    ]
    assert all(len(x) == 1024 for x in rows)
    t = time.monotonic()
    spec = json.load(open("plan.json"))
    llm = LLM(
        hf_overrides={}
        if os.getenv("NATIVE") == "1"
        else dict(architectures=["GeneratedLatent"]),
        model=path,
        tensor_parallel_size=spec["tp"],
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        enforce_eager=mode == "eager",
        gpu_memory_utilization=0.95,
        generation_config="vllm",
        seed=0,
        **(
            {"compilation_config": {"cudagraph_mode": "NONE"}}
            if mode == "nograph"
            else {}
        ),
    )
    print("LOADED", time.monotonic() - t)
    sp = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, detokenize=False)
    prompts = [dict(prompt_token_ids=x) for x in rows]
    for b in [1, 4]:
        times = []
        for rep in range(4):
            t = time.monotonic()
            out = []
            for i in range(0, 4, b):
                out.extend(llm.generate(prompts[i : i + b], sp, use_tqdm=False))
            dt = time.monotonic() - t
            ids = [list(x.outputs[0].token_ids) for x in out]
            assert len(ids) == 4 and all(len(x) == 32 for x in ids)
            times.append(dt)
        print(
            mode,
            "batch",
            b,
            "seconds",
            times[1:],
            "tokens/s",
            128 / statistics.median(times[1:]),
        )


if __name__ == "__main__":
    main()
