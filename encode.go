package maia3

import (
	"fmt"
	"strings"

	"github.com/notnil/chess"
)

func parsePosition(fen string) (*chess.Position, error) {
	fields := strings.Fields(fen)
	if len(fen) > 256 || len(fields) != 6 {
		return nil, fmt.Errorf("expected a six-field FEN")
	}
	option, err := chess.FEN(strings.Join(fields, " "))
	if err != nil {
		return nil, fmt.Errorf("invalid FEN: %w", err)
	}
	pos := chess.NewGame(option).Position()
	kings := [2]int{}
	for _, piece := range pos.Board().SquareMap() {
		if piece.Type() == chess.King {
			if piece.Color() == chess.White {
				kings[0]++
			} else {
				kings[1]++
			}
		}
	}
	if kings != [2]int{1, 1} {
		return nil, fmt.Errorf("FEN must contain exactly one king per side")
	}
	// Clean stale castling rights so the chess library cannot generate castles
	// with missing rooks. python-chess performs this cleanup itself.
	var rights strings.Builder
	for _, color := range []chess.Color{chess.White, chess.Black} {
		rank := chess.Rank1
		if color == chess.Black {
			rank = chess.Rank8
		}
		for _, side := range []chess.Side{chess.KingSide, chess.QueenSide} {
			file, label := chess.FileH, byte('K')
			if side == chess.QueenSide {
				file, label = chess.FileA, 'Q'
			}
			if color == chess.Black {
				label += 'a' - 'A'
			}
			if pos.CastleRights().CanCastle(color, side) &&
				pos.Board().Piece(chess.NewSquare(chess.FileE, rank)) == chess.NewPiece(chess.King, color) &&
				pos.Board().Piece(chess.NewSquare(file, rank)) == chess.NewPiece(chess.Rook, color) {
				rights.WriteByte(label)
			}
		}
	}
	cleaned := rights.String()
	if cleaned == "" {
		cleaned = "-"
	}
	if fields[2] != cleaned {
		fields[2] = cleaned
		option, err = chess.FEN(strings.Join(fields, " "))
		if err != nil {
			return nil, err
		}
		pos = chess.NewGame(option).Position()
	}
	return pos, nil
}

func tokenize(pos *chess.Position) []float32 {
	x := make([]float32, 64*12)
	for square, piece := range pos.Board().SquareMap() {
		sq, color := int(square), piece.Color()
		if pos.Turn() == chess.Black {
			sq ^= 56
			color = color.Other()
		}
		channel := strings.Index("pnbrqk", piece.Type().String())
		if color == chess.Black {
			channel += 6
		}
		x[sq*12+channel] = 1
	}
	return x
}

func encodeHistory(fens []string) ([]float32, *chess.Position, error) {
	if len(fens) == 0 {
		return nil, nil, fmt.Errorf("history must contain at least the current FEN")
	}
	if len(fens) > 8 {
		fens = fens[len(fens)-8:]
	}
	boards := make([][]float32, len(fens))
	var current *chess.Position
	for i, fen := range fens {
		pos, err := parsePosition(fen)
		if err != nil {
			return nil, nil, fmt.Errorf("history position %d: %w", i, err)
		}
		boards[i], current = tokenize(pos), pos
	}
	x := make([]float32, 64*96)
	padding := 8 - len(boards)
	for square := range 64 {
		for slot := range 8 {
			board := boards[max(0, slot-padding)]
			copy(x[square*96+slot*12:], board[square*12:(square+1)*12])
		}
	}
	return x, current, nil
}
