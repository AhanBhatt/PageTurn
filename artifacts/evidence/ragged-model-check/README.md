# Full-model ragged batch checks

Both parametrized checks passed on the RTX 5070 Laptop GPU with the
locked v1 environment. The run checked four simultaneous requests at
lengths 63, 64, 127 and 2,050 with four teacher-forced predictions per
request. Both backends kept the expected per-request positions, kept
physical pages disjoint and released all live cache memory. PageTurn
also passed the per-request sealing and split-attention assertions.

```bash
source scripts/activate.sh
python -m pytest -q -s tests/gpu/test_model_integration.py \
    -k test_ragged_model_decode --junit-xml=artifacts/results/ragged.xml
```

[JUnit results](pytest.xml) · [Test log](pytest.log)
