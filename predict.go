package maia3

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/notnil/chess"
)

const StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

type Move struct {
	UCI         string  `json:"uci"`
	Probability float32 `json:"probability"`
}

// WDL is a human-game outcome distribution, rather than a searched evaluation.
type WDL struct {
	Win  float32 `json:"win"`
	Draw float32 `json:"draw"`
	Loss float32 `json:"loss"`
}

type Prediction struct {
	Moves                   []Move  `json:"moves"`
	WhiteExpectedScore      float32 `json:"white_expected_score"`
	SideToMoveExpectedScore float32 `json:"side_to_move_expected_score"`
	WhiteWDL                WDL     `json:"white_wdl"`
	SideToMoveWDL           WDL     `json:"side_to_move_wdl"`
}

// Predict repeats the current position in all eight history slots, matching
// upstream's default UCI mode. Elo inputs are continuous, clamped to [0,5000];
// a 600 input differs from 800, but is not a measured playing-strength rating.
func (m *Model) Predict(fen string, eloSelf, eloOpponent int) (*Prediction, error) {
	return m.PredictWithHistory([]string{fen}, eloSelf, eloOpponent)
}

// PredictWithHistory accepts chronological FENs, current position last. It uses
// the most recent eight and left-pads short histories with their earliest FEN.
// Each position is mirrored independently using its own side to move, as in
// upstream. Callers are responsible for supplying a coherent game history.
func (m *Model) PredictWithHistory(fens []string, eloSelf, eloOpponent int) (*Prediction, error) {
	if eloSelf < 0 || eloOpponent < 0 {
		return nil, fmt.Errorf("Elo must be non-negative")
	}
	tokens, pos, err := encodeHistory(fens)
	if err != nil {
		return nil, err
	}
	moves := pos.ValidMoves()
	if len(moves) == 0 {
		return nil, fmt.Errorf("position has no legal moves (checkmate or stalemate)")
	}
	black := pos.Turn() == chess.Black
	logits, value := m.forward(tokens, eloSelf, eloOpponent)
	legal := make([]float32, len(moves))
	uci := make([]string, len(moves))
	for i, move := range moves {
		uci[i] = (chess.UCINotation{}).Encode(pos, move)
		mirrored := uci[i]
		if black {
			mirrored = mirrorMove(mirrored)
		}
		index, err := moveIndex(mirrored)
		if err != nil {
			return nil, err
		}
		legal[i] = logits[index]
	}
	softmax(legal)
	softmax(value) // Upstream's labels are loss, draw, win for the side to move.
	for _, v := range value {
		if !finite(v) {
			return nil, fmt.Errorf("non-finite model value")
		}
	}
	stm := WDL{Win: value[2], Draw: value[1], Loss: value[0]}
	white := stm
	if black {
		white.Win, white.Loss = white.Loss, white.Win
	}
	prediction := &Prediction{
		Moves: make([]Move, len(moves)), SideToMoveWDL: stm, WhiteWDL: white,
		WhiteExpectedScore: white.Win + white.Draw/2, SideToMoveExpectedScore: stm.Win + stm.Draw/2,
	}
	for i, move := range uci {
		if !finite(legal[i]) {
			return nil, fmt.Errorf("non-finite model probability")
		}
		prediction.Moves[i] = Move{move, legal[i]}
	}
	sort.Slice(prediction.Moves, func(i, j int) bool {
		if prediction.Moves[i].Probability == prediction.Moves[j].Probability {
			return prediction.Moves[i].UCI < prediction.Moves[j].UCI
		}
		return prediction.Moves[i].Probability > prediction.Moves[j].Probability
	})
	return prediction, nil
}

func finite(v float32) bool { return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) }

func mirrorMove(move string) string {
	b := []byte(move)
	b[1], b[3] = '9'-b[1]+'0', '9'-b[3]+'0'
	return string(b)
}

func moveIndex(move string) (int, error) {
	if len(move) != 4 && len(move) != 5 {
		return 0, fmt.Errorf("invalid UCI move %q", move)
	}
	for _, i := range []int{0, 2} {
		if move[i] < 'a' || move[i] > 'h' || move[i+1] < '1' || move[i+1] > '8' {
			return 0, fmt.Errorf("invalid UCI move %q", move)
		}
	}
	from := int(move[0]-'a') + 8*int(move[1]-'1')
	to := int(move[2]-'a') + 8*int(move[3]-'1')
	if len(move) == 4 {
		return from*64 + to, nil
	}
	piece := strings.IndexByte("qrbn", move[4])
	if from/8 != 6 || to/8 != 7 || piece < 0 {
		return 0, fmt.Errorf("invalid mirrored promotion %q", move)
	}
	return 4096 + (from%8*8+to%8)*4 + piece, nil
}
