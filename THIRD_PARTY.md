# Third-party projects and assets

- Qwen2.5-1.5B-Instruct provides the unmodified model weights and tokenizer under Apache-2.0. The download retains the checkpoint license. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
- HuggingFaceTB supplies the SmolLM2-360M-Instruct weights and tokenizer. The [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) identifies Apache-2.0. [Pinned checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951)
- Transformers supplies Qwen2 and Llama layers and rotary implementations under Apache-2.0. [Transformers v4.57.1](https://github.com/huggingface/transformers/tree/v4.57.1)
- FlashInfer supplies BF16 prefill and the paged BF16 baseline under Apache-2.0. [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
- Triton supplies the kernel compiler. The online softmax design references its fused attention tutorial. [Triton](https://github.com/triton-lang/triton), [fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
- KIVI motivated the choice of separate key and value scale axes. PageTurn uses the symmetric INT8 scheme in its build specification. [KIVI paper](https://proceedings.mlr.press/v235/liu24bz.html)
- WikiText-2 raw is distributed by Salesforce under CC BY-SA 3.0. [Dataset and attribution](https://huggingface.co/datasets/Salesforce/wikitext)
- The RULER submodule retains its original license and notices. [NVIDIA RULER](https://github.com/NVIDIA/RULER)
