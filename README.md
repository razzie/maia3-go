# Maia3 in pure Go

Native CPU inference for Maia-3 (Chessformer), in a standalone Go module. No
Python, PyTorch installation, ONNX Runtime, CGO, or C/C++ inference library is
needed. Original float32 `.pt` checkpoints are read directly as data.

Includes a reusable library, HTTP API, UCI engine, CLI, playable terminal example, and a
small Docker image. Supports the released **5M**, **23M**, **79M**, and **3M
ablation** architectures; start with 5M for CPU use.

This subproject is **AGPL-3.0**, following the upstream Maia3 implementation.
See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Docker

From this directory:

```sh
docker compose up --build -d
docker compose logs -f maia3
```

The download service fetches the pinned official 5M checkpoint (21 MB), verifies
its SHA-256, and caches it in a Docker volume. The non-root API then starts at
`http://127.0.0.1:8081`. The final image contains a static Go binary and CA
certificates. Models are mounted read-only while serving. Inference works
without networking after the checkpoint is downloaded.

```sh
curl -s http://localhost:8081/healthz
curl -s http://localhost:8081/predict \
  -H 'Content-Type: application/json' \
  --data '{
    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "elo_self": 600,
    "elo_opponent": 800
  }'
```

The response contains every legal UCI move sorted by probability, plus
`side_to_move_wdl`, `white_wdl`, `side_to_move_expected_score`, and
`white_expected_score`. Expected score is `win + draw/2`. WDL predicts human-game
outcomes; it is not a searched engine evaluation. Ratings default to 1500.

An optional `history` array contains up to seven **previous** FENs in
chronological order; `fen` remains the current position. Without it, the current
position is repeated in all eight history slots, matching upstream's default
UCI mode. Invalid JSON, unknown fields, invalid inputs, terminal positions, and
oversized histories return HTTP 400. Concurrent requests beyond the single
active prediction return HTTP 503 with `Retry-After: 1`.

`docker compose down` stops the API and preserves the model cache.

## Local Go and playing

Go 1.24 or newer:

```sh
CGO_ENABLED=0 go build -buildvcs=false -o maia3 ./cmd/maia3
./maia3 download -type 5m
./maia3 infer -elo-self 600 -elo-opponent 800
./maia3 infer -fen 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
./maia3 serve -addr 127.0.0.1:8081
./maia3 uci -model models/maia3-5m.pt

go run -buildvcs=false ./examples/play -bot-elo 600 -human-elo 800
```

The terminal example plays Black, samples the policy, and keeps real move
history. You play White: enter UCI moves such as `e2e4`, `g1f3`, or `e7e8q`, and
`quit` to exit. You can also experiment with `-temperature 2 -top-k 5 -top-p 0.85`.

To select another checkpoint size:

```sh
./maia3 download -type 23m
./maia3 infer -model models/maia3-23m.pt -elo-self 600 -elo-opponent 800
```

Available downloads are `5m` (21 MB), `23m` (92 MB), `79m` (316 MB), and `3m`
(13 MB, research ablation). Downloads are atomic and checksum-verified; corrupt
cached files are reported without replacement. `-dir` changes the download
directory. The loader infers the supported architecture from tensor shapes.

## Library

This is the module `maia3-go`, package `maia3`. It has no dependency on the parent
Maia2 module, HTTP service, or Docker. To use it from another local Go project:

```sh
go mod edit -require=maia3-go@v0.0.0 \
  -replace=maia3-go=/absolute/path/to/maia2-go/maia3-go
```

Add the import below and run `go mod tidy`. A remote `go get` installation would
require publishing the module under its repository path.

```go
package main

import (
    "fmt"
    "log"

    maia3 "maia3-go"
)

func main() {
    model, err := maia3.Load("/path/to/models/maia3-5m.pt")
    if err != nil {
        log.Fatal(err)
    }
    prediction, err := model.Predict(maia3.StartFEN, 600, 800)
    if err != nil {
        log.Fatal(err)
    }
    move, err := prediction.Sample()
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println(move.UCI)
}
```

Load once and reuse across games and rating levels. `Predict` and
`PredictWithHistory` are safe for concurrent calls and use independent temporary
buffers. The history method accepts chronological FENs **including the current
position last**, retains the most recent eight, and pads short histories with
their earliest retained position:

```go
prediction, err := model.PredictWithHistory(fens, botElo, humanElo)
```

Each historical position is mirrored independently using its own side to move,
matching upstream. Callers supply coherent game history; the library validates
each retained FEN, but does not check whether successive FENs are consecutive.

Other public APIs:

- `Download(ctx, "5m", "models")`: explicitly download or verify a checkpoint;
  neither loading nor prediction downloads anything automatically.
- `prediction.Moves`: inspect the full legal-move distribution.
- `prediction.Sample()`: sample the native policy.
- `prediction.SampleWithOptions(SamplingOptions{Temperature: 2, TopK: 5, TopP: 0.85})`:
  flatten/sharpen the policy and filter candidates. Top-p keeps the smallest
  sorted prefix reaching its threshold after top-k and temperature adjustment.
  Zero-valued options preserve native sampling; temperature 0 defaults to 1,
  top-k 0 disables its filter, and top-p 0 or 1 disables its filter. The returned
  move retains its original model probability and the prediction is not mutated.

## Beginner ratings

**One checkpoint covers all rating inputs.** Checkpoint sizes trade CPU/memory
for prediction accuracy; they are not difficulty levels. The model uses
continuous Elo embeddings, clamped to 0–5000, for both players. Inputs such as
600 and 800 produce different conditioning, unlike Maia2's shared `<1100`
category. On the bot's turn, pass the bot's rating first and the human's second,
regardless of color.

These are human-move conditioning inputs, not measured bot playing strengths.
The rating pool, time control, and sampling policy affect actual strength.
Temperature/top-k/top-p settings are experimental controls, not certified
600–800 Elo presets. No extra model download is needed to change these inputs.

## UCI chess GUIs

Build and download a checkpoint using the commands above, then configure your
chess GUI to launch the `maia3` binary with arguments
`uci -model /absolute/path/to/models/maia3-5m.pt`. The model path is local; this
command does not download checkpoints. Protocol output goes to stdout and
startup logs go to stderr.

The engine advertises `EloSelf` and `EloOpponent` options (integers from 0 to
5000, both defaulting to 1500). `EloSelf` always refers to Maia's side, regardless
of color. For example, a GUI sends:

```text
uci
setoption name EloSelf value 600
setoption name EloOpponent value 800
isready
position startpos moves e2e4
go wtime 60000 btime 60000
```

Each `go` samples one legal move from the native policy and emits `bestmove`.
`position startpos` and six-field `position fen` support optional UCI move lists;
the most recent eight positions become model history. `ucinewgame` resets that
history. Checkmate and stalemate return `bestmove 0000`.

This is policy inference without tree search: clock, depth, node, and mate limits
do not change the evaluation, and no centipawn scores are reported. `searchmoves`
restricts sampling. `go infinite` holds its result until `stop`; `go ponder`
holds it until `ponderhit` or `stop`. `isready` and `quit` remain responsive during
inference. `stop` releases a finished result immediately, or waits for the current
forward pass, which cannot be interrupted. Rating inputs describe human move
conditioning, not measured engine strength.

## Verification

Run checks from this subdirectory; parent-module `go test ./...` does not traverse
this standalone nested module.

```sh
CGO_ENABLED=0 go test ./...
go test -race ./...
go vet ./...

# Optional real-checkpoint tests. Download all four variants first.
./maia3 download -type 5m
./maia3 download -type 23m
./maia3 download -type 79m
./maia3 download -type 3m
MAIA3_TEST_MODELS_DIR="$PWD/models" CGO_ENABLED=0 go test ./... -v -count=1
```

The regular suite checks matrix operations and normalization, all 408 reference
encodings and legal masks, promotion indexing, invalid inputs, sampling,
checkpoint decoding, download integrity, HTTP behavior, and UCI sessions. Real-checkpoint
tests skip unless `MAIA3_TEST_MODELS_DIR` is set.

On linux/amd64, the original 5M checkpoint passed 408 independent reference cases:

| Check | Maximum absolute error |
| --- | ---: |
| Legal policy logits | 2.10e-5 |
| Legal move probabilities | 5.78e-6 |
| WDL probabilities | 6.83e-7 |

The cases include 60 opening/middlegame/endgame positions, both colors,
promotions, six rating pairs including 600/600 and 800/800, and short/full/long histories.
All four released sizes were loaded and exercised with distinct 600 and 800
inputs. Numerical reference parity is measured for **5M**; larger variants have
loading/inference checks rather than independent parity measurements.

Reference JSON was generated with an independently exported model via a
temporary Node/ONNX process. No Python was executed. That reference runtime is
not a project dependency; Go tests consume the committed data directly. See
[testdata/README.md](testdata/README.md) for hashes and provenance.

## Sources and scope

The forward pass follows [CSSLab/maia3 at 1e13597](https://github.com/CSSLab/maia3/tree/1e13597c42d4858b7cfd7cfdae01e297263364b2):
eight post-normalized transformer blocks, geometric attention bias, continuous
Elo embeddings, a source/destination policy head, promotion biases, and a WDL
head. The unused clock-time head is not loaded. Gonum supplies pure Go BLAS;
GoPickle decodes only whitelisted checkpoint metadata classes; notnil/chess
maintains legal chess positions. Shapes, storage sizes, and finite weights are
validated. Legacy `smolgen` tensor names are normalized to `gab` as upstream does.

This implements CPU position inference and move sampling. GPU execution,
training, quantized checkpoints, and searched evaluations
are outside this version. Use trusted local model files. Downloads come from
pinned revisions of the [official model repositories](https://huggingface.co/UofTCSSLab).
