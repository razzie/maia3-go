// Package uci adapts policy inference to the Universal Chess Interface.
package uci

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	maia3 "maia3-go"

	"github.com/notnil/chess"
)

type predictor interface {
	PredictWithHistory([]string, int, int) (*maia3.Prediction, error)
}

type result struct {
	move string
	err  error
}

// Run serves one UCI session. The caller owns in and out, and should close in
// after return to release a pending read. Inference is not interruptible, but
// readiness, quit, and context cancellation remain responsive while it runs.
func Run(ctx context.Context, in io.Reader, out io.Writer, model predictor) error {
	lines := make(chan string)
	readErr := make(chan error, 1)
	done := make(chan struct{})
	defer close(done)
	go func() {
		scanner := bufio.NewScanner(in)
		scanner.Buffer(make([]byte, 4096), 1024*1024)
		for scanner.Scan() {
			select {
			case lines <- scanner.Text():
			case <-done:
				return
			}
		}
		readErr <- scanner.Err()
		close(lines)
	}()

	history := []string{maia3.StartFEN}
	self, opponent := 1500, 1500
	var pending chan result
	var completed *result
	var hold, discard bool
	var writeErr error
	write := func(format string, args ...any) {
		if writeErr == nil {
			_, writeErr = fmt.Fprintf(out, format+"\n", args...)
		}
	}
	finish := func(r result) {
		if r.err != nil {
			write("info string %s", r.err)
		}
		write("bestmove %s", r.move)
	}
	for {
		if writeErr != nil {
			return writeErr
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case r := <-pending:
			pending = nil
			if discard {
				continue
			}
			if hold {
				completed = &r
			} else {
				finish(r)
			}
		case line, ok := <-lines:
			if !ok {
				return <-readErr
			}
			fields := strings.Fields(line)
			if len(fields) == 0 {
				continue
			}
			switch fields[0] {
			case "uci":
				write("id name Maia3 Go")
				write("id author Maia3 contributors")
				write("option name EloSelf type spin default 1500 min 0 max 5000")
				write("option name EloOpponent type spin default 1500 min 0 max 5000")
				write("uciok")
			case "isready":
				write("readyok")
			case "setoption":
				if len(fields) == 5 && fields[1] == "name" && fields[3] == "value" {
					target := &self
					switch strings.ToLower(fields[2]) {
					case "eloself":
					case "eloopponent":
						target = &opponent
					default:
						continue
					}
					value, err := strconv.Atoi(fields[4])
					if err != nil || value < 0 || value > 5000 {
						write("info string rating must be an integer from 0 to 5000")
					} else {
						*target = value
					}
				}
			case "ucinewgame", "position":
				var next []string
				var err error
				if fields[0] == "ucinewgame" {
					next = []string{maia3.StartFEN}
				} else {
					next, err = position(fields[1:])
				}
				if err != nil {
					write("info string invalid position: %s", err)
					// Do not play from a stale position after a rejected command.
					history = nil
				} else {
					history = next
				}
				discard, completed = true, nil
			case "go":
				if pending != nil || completed != nil {
					write("info string inference busy; send stop and wait for bestmove")
					continue
				}
				hold = slices.Contains(fields[1:], "infinite") || slices.Contains(fields[1:], "ponder")
				discard = false
				pending = make(chan result, 1)
				go func(results chan<- result, fens []string, self, opponent int, args []string) {
					results <- infer(model, fens, self, opponent, args)
				}(pending, slices.Clone(history), self, opponent, fields[1:])
			case "stop", "ponderhit":
				hold = false
				if completed != nil {
					finish(*completed)
					completed = nil
				}
			case "quit":
				return nil
			}
		}
	}
}

func position(fields []string) ([]string, error) {
	fen := maia3.StartFEN
	if len(fields) == 0 {
		return nil, fmt.Errorf("expected startpos or fen")
	}
	switch fields[0] {
	case "startpos":
		fields = fields[1:]
	case "fen":
		if len(fields) < 7 {
			return nil, fmt.Errorf("expected six FEN fields")
		}
		fen, fields = strings.Join(fields[1:7], " "), fields[7:]
	default:
		return nil, fmt.Errorf("expected startpos or fen")
	}
	option, err := chess.FEN(fen)
	if err != nil {
		return nil, err
	}
	pos := chess.NewGame(option).Position()
	// Reject malformed boards before asking the chess library for legal moves.
	kings := [2]int{}
	for _, piece := range pos.Board().SquareMap() {
		if piece.Type() == chess.King {
			kings[int(piece.Color())-1]++
		}
	}
	if kings != [2]int{1, 1} {
		return nil, fmt.Errorf("FEN must contain exactly one king per side")
	}
	history := []string{pos.String()}
	if len(fields) > 0 {
		if fields[0] != "moves" {
			return nil, fmt.Errorf("expected moves")
		}
		for _, uci := range fields[1:] {
			var legal *chess.Move
			for _, move := range pos.ValidMoves() {
				// notnil/chess can generate castles from stale FEN rights.
				if move.HasTag(chess.KingSideCastle) || move.HasTag(chess.QueenSideCastle) {
					file := chess.FileH
					if move.HasTag(chess.QueenSideCastle) {
						file = chess.FileA
					}
					rook := chess.NewSquare(file, move.S1().Rank())
					if pos.Board().Piece(move.S1()) != chess.NewPiece(chess.King, pos.Turn()) ||
						pos.Board().Piece(rook) != chess.NewPiece(chess.Rook, pos.Turn()) {
						continue
					}
				}
				if (chess.UCINotation{}).Encode(pos, move) == uci {
					legal = move
					break
				}
			}
			if legal == nil {
				return nil, fmt.Errorf("illegal move %q", uci)
			}
			pos = pos.Update(legal)
			history = append(history, pos.String())
			if len(history) > 8 {
				history = history[1:]
			}
		}
	}
	return history, nil
}

func infer(model predictor, history []string, self, opponent int, args []string) result {
	r := result{move: "0000"}
	if len(history) == 0 {
		r.err = fmt.Errorf("set a valid position before go")
		return r
	}
	option, err := chess.FEN(history[len(history)-1])
	if err != nil {
		r.err = err
		return r
	}
	if len(chess.NewGame(option).Position().ValidMoves()) == 0 {
		return r
	}
	prediction, err := model.PredictWithHistory(history, self, opponent)
	if err != nil {
		r.err = err
		return r
	}
	if i := slices.Index(args, "searchmoves"); i >= 0 {
		moves := make([]maia3.Move, 0, len(prediction.Moves))
		for _, move := range prediction.Moves {
			if slices.Contains(args[i+1:], move.UCI) {
				moves = append(moves, move)
			}
		}
		prediction = &maia3.Prediction{Moves: moves}
	}
	move, err := prediction.Sample()
	if err != nil {
		r.err = err
	} else {
		r.move = move.UCI
	}
	return r
}
