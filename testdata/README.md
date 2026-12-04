# Reference provenance

`golden-5m.json` contains 408 generated cases: 60 positions × six rating pairs,
plus eight history lengths × six rating pairs. It records nonzero input-token
indices, every legal move's policy index/logit/probability, three value logits,
and the side-to-move WDL distribution in loss/draw/win order.

The independent reference was the ONNX export bundled in `maia3-js@0.2.0`, run
on CPU with `onnxruntime-node@1.27.0` and `chess.js@1.4.0`. Tokenization used the
package's `buildHistoryTokens`; move indices used its 4,352-entry move list.
Legal logits were normalized with a stable softmax. No Python was executed.
The Node/ONNX tools were temporary verification tools outside this project;
normal Go builds and tests require none of them.

- Official Maia3 source: `CSSLab/maia3` commit
  `1e13597c42d4858b7cfd7cfdae01e297263364b2`.
- Official checkpoint: `UofTCSSLab/Maia3-5M`, revision
  `b6559de2398d7140b985f28fd2c19fb5e47ddabe`, `maia3-5m.pt`.
- Checkpoint SHA-256:
  `ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f`.
- Reference ONNX SHA-256:
  `f7bd01b3e41dceb5e93eb9f4c61e9c4db8b35411effd1d8c984b006cd74bb804`.
- Published reference package:
  https://registry.npmjs.org/maia3-js/-/maia3-js-0.2.0.tgz
- Base position list: `IndieFoundry/maia2-onnx` commit
  `abe12b13a546d5cdad2ace53343adcf721537b08`, `fixtures/positions.json`.
  Its MIT notice is retained in `POSITIONS_LICENSE`.

History cases are prefixes of the legal line:
`e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5`, including its initial position,
at lengths 2, 3, 4, 5, 6, 7, 8, and 13. Rating pairs are 600/600, 800/800,
1000/1500, 1500/1000, 2000/2000, and 2600/2600.

The Go implementation loads original checkpoint weights and never consumes the
ONNX file. Comparing its raw legal logits as well as policy and WDL outputs
checks the independent forward pass, while token indices and legal masks check
encoding separately.
