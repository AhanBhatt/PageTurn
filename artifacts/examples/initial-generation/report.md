# pageturn-int8 generation

The GPU needs a page table to read the cache in the right order because the blocks of keys and values are kept in fixed blocks of sixty-four tokens, and these blocks can sit in any physical order in memory. Without a page table, the GPU would not know which block of tokens to read next, and it would have to read the entire cache to find the correct block. This would be inefficient and slow down the generation of tokens. A page table allows the GPU to quickly

One interactive run including first-use overhead. See [events](raw.jsonl).
