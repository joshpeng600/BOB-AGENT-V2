# Source revisions for the V2 studies

The public repository imported the V1 baseline with a different Git history. The starting public and research revisions have identical file trees. For each release step, the table maps the original revision used in the study notes to the corresponding public commit with the same Git tree. The recorded run identifiers remain unchanged.

To reproduce a study, check out the public revision corresponding to its original revision. Compare the output of `git rev-parse HEAD^{tree}` with the last column. Use the [protocol guide](../tools/FEEDBACK_STUDY.md) for model, data and evaluation settings. Identical sources do not guarantee identical numerical results on different hardware.

| Original revision | GitHub revision | Git tree |
|---|---|---|
| `b309d5b123da01d832469295d59d47808de869ff` | [`9e120d1d3a`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/9e120d1d3a5c23c3a892671ce2c13b4bde2cad84) | `8eff0731d94a061ed6295df92c6a47a666bc186d` |
| `7e557971ebea485f6e25985bd760a685edc9d97f` | [`fd4830c7ee`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/fd4830c7eefd3b698f97ad185e4789e2600033c7) | `d33d7b1208d2c503b760b2b48bd64c6626784fe3` |
| `ea07cedb0635ab9217d4ef58e145dd7a40710135` | [`0891a7ac76`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/0891a7ac76e4221c871fdd39441575f62dad27df) | `00fb3bec828b894ca0b4b1829b5b7e643de0f5d1` |
| `e6e4523252a2630da16da0dc51cd3116f0e4ec4c` | [`c1a0e45aca`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/c1a0e45aca8692e563d138f5715b36244a2b82d9) | `86c61beb647f00a116f0886ce0f4f60480e83e21` |
| `00aa57457f5a998a1d167bf563a69835c5ccfd0e` | [`0be9f52d73`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/0be9f52d73db359846191664737ddf5128428dca) | `b54c608e0d9b7d14064779436e8840ed91872afd` |
| `6b052d66e88eb7fe7c3d0a5f1e9ade2fcb87589a` | [`753c8e49a7`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/753c8e49a7687e9f327a06604964b79ad9fbb355) | `4eaed7f04e30ae53848195703b2f78a66f474260` |
| `fd1176f08ea12d143f53bec36ea81f5088b7a986` | [`1ea603a47b`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/1ea603a47bfcd3ce811f7b24533ce1511e263899) | `c9dfa875d4d3a638ae4a630479a7fe2355803c14` |
| `3e6b43b24fccc8e52445be6ce117772ccde1858d` | [`e0eefdcb69`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/e0eefdcb697c466bd0db70ae1a0ce7dca64c0741) | `501578f4fb4e26b10169a3f5769fd901041b7854` |
| `762dda703d1d9d0a7f4d5da365f217b60268271c` | [`989b2c1389`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/989b2c13894f36c4d44aa7c820fd746d4e980abc) | `f6c56fd3090d3900d5fa4aa0458f32e7d25f3cfa` |
| `b67e540cbe52d7ea008a3acc68489a7c7af78c42` | [`ba9b9728c3`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/ba9b9728c3a9847ba4e05a5180d647c9541cdbec) | `8bc480ec9c61dd2b80c8bf4565fe9d74c43b0381` |
| `4d6c6a8fbd3ad8249f8f98ac8a0f6b1f6ad1be57` | [`668c1e3e8e`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/668c1e3e8eafedbc5bda577043a1b1f71c9dae08) | `b38f692e905bf2c20e394f42c4f37d041a0e5651` |
| `9e933693de194be3744ffb7356ffa9bc307470a1` | [`e8b507449a`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/e8b507449abe406efa433af39affa8d3ed186545) | `faf5ad7c55ca656b7c5464a9d29927939a7f304a` |
| `1ebb436d286084463efee219a7ee81d401187a10` | [`0b59d991bb`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/0b59d991bbe61ff0f247c035dc2c9267f09533e2) | `e8d7da6fcad3fb019dbedb774041609250fa5d98` |
| `491e7e7ac5bebecd02c203ed2632f72b97e79cd6` | [`864b7cab3c`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/864b7cab3cd3b91e3f61c23b252ee535ea364028) | `7c3680a63b9007202000ff8fe6d900f9ca9a42f6` |
| `573e189d4bfa6a8dc90b1c02efe010a6a50b21b6` | [`6a8110095e`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/6a8110095e4b017405139ece865a7bf2461febdb) | `60588746244c6c2701d9c247645914f9b24db43d` |
| `1575766edc4673decb195ee5afb4fc64e248d41d` | [`177a9614f1`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/177a9614f1f1bc4d95d322e8817a9f33409046bd) | `23f69101eedd3f37d0d01e588d827aac2f5b7ad1` |
| `f7d84132dc731f893f76ec58aa4d2ff51e215248` | [`77649cfa91`](https://github.com/joshpeng600/BOB-AGENT-V2/commit/77649cfa910b8fec28211f94b48f7d28c7370fdf) | `0ad6a3667b6246275db37e80474708a87807db63` |
