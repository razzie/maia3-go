package uci

import (
	"bufio"
	"context"
	"errors"
	"io"
	"strings"
	"testing"
	"time"

	maia3 "maia3-go"
)

type predictFunc func([]string, int, int) (*maia3.Prediction, error)

func (f predictFunc) PredictWithHistory(h []string, self, opponent int) (*maia3.Prediction, error) {
	return f(h, self, opponent)
}

func TestPosition(t *testing.T) {
	for _, command := range []string{
		"startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1",
		"fen 4k3/P7/8/8/8/8/8/4K3 w - - 0 1 moves a7a8n",
		"startpos moves e2e4 a7a6 e4e5 d7d5 e5d6",
	} {
		t.Run(command, func(t *testing.T) {
			history, err := position(strings.Fields(command))
			if err != nil {
				t.Fatal(err)
			}
			if len(history) > 8 || len(history) < 2 {
				t.Fatalf("history length: %d", len(history))
			}
			if command[0] == 's' && strings.Contains(command, "e1g1") && !strings.Contains(history[7], "RNBQ1RK1 b") {
				t.Fatalf("castling was not applied: %s", history[7])
			}
		})
	}
	for _, command := range []string{
		"", "fen bad", "startpos garbage", "startpos moves e2e5",
		"fen 8/8/8/8/8/8/8/8 w - - 0 1", "startpos moves e2e4 e2e3",
		"fen 4k3/8/8/8/8/8/8/4K3 w K - 0 1 moves e1g1",
	} {
		if _, err := position(strings.Fields(command)); err == nil {
			t.Errorf("accepted %q", command)
		}
	}
}

func TestInfer(t *testing.T) {
	model := predictFunc(func(h []string, self, opponent int) (*maia3.Prediction, error) {
		if len(h) != 1 || h[0] != maia3.StartFEN || self != 600 || opponent != 800 {
			t.Errorf("unexpected prediction inputs: %v %d %d", h, self, opponent)
		}
		return &maia3.Prediction{Moves: []maia3.Move{{UCI: "e2e4", Probability: .8}, {UCI: "d2d4", Probability: .2}}}, nil
	})
	r := infer(model, []string{maia3.StartFEN}, 600, 800, strings.Fields("wtime 1000 searchmoves d2d4 depth 1"))
	if r.err != nil || r.move != "d2d4" {
		t.Fatalf("restricted move: %+v", r)
	}
	r = infer(model, []string{maia3.StartFEN}, 600, 800, []string{"searchmoves", "a1a8"})
	if r.err == nil || r.move != "0000" {
		t.Fatalf("empty restriction: %+v", r)
	}
	unused := predictFunc(func([]string, int, int) (*maia3.Prediction, error) {
		t.Error("prediction called for terminal/invalid position")
		return nil, errors.New("unexpected prediction")
	})
	for _, fen := range []string{
		"7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
		"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
	} {
		if r := infer(unused, []string{fen}, 600, 800, nil); r.move != "0000" || r.err != nil {
			t.Fatalf("terminal: %+v", r)
		}
	}
	if r := infer(unused, nil, 600, 800, nil); r.err == nil {
		t.Fatal("accepted missing history")
	}
	broken := predictFunc(func([]string, int, int) (*maia3.Prediction, error) {
		return nil, errors.New("inference failed")
	})
	if r := infer(broken, []string{maia3.StartFEN}, 600, 800, nil); r.err == nil || r.move != "0000" {
		t.Fatalf("prediction error: %+v", r)
	}
}

type session struct {
	in    *io.PipeWriter
	lines chan string
	end   chan error
}

func startSession(t *testing.T, model predictor) *session {
	t.Helper()
	reader, input := io.Pipe()
	output, writer := io.Pipe()
	s := &session{input, make(chan string, 64), make(chan error, 1)}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() {
		cancel()
		input.Close()
		reader.Close()
		writer.Close()
		output.Close()
	})
	go func() { s.end <- Run(ctx, reader, writer, model) }()
	go func() {
		scanner := bufio.NewScanner(output)
		for scanner.Scan() {
			s.lines <- scanner.Text()
		}
	}()
	return s
}

func (s *session) send(t *testing.T, command string) {
	t.Helper()
	if _, err := io.WriteString(s.in, command+"\n"); err != nil {
		t.Fatal(err)
	}
}

func (s *session) expect(t *testing.T, prefix string) string {
	t.Helper()
	select {
	case line := <-s.lines:
		if !strings.HasPrefix(line, prefix) {
			t.Fatalf("expected %q, got %q", prefix, line)
		}
		return line
	case <-time.After(5 * time.Second):
		t.Fatalf("timeout waiting for %q", prefix)
		return ""
	}
}

func TestSession(t *testing.T) {
	called := make(chan struct{})
	release := make(chan struct{})
	defer close(release)
	s := startSession(t, predictFunc(func(h []string, self, opponent int) (*maia3.Prediction, error) {
		if self != 600 || opponent != 800 || len(h) != 2 || !strings.Contains(h[1], "4P3") {
			t.Errorf("unexpected inputs: %v %d %d", h, self, opponent)
		}
		close(called)
		<-release
		return &maia3.Prediction{Moves: []maia3.Move{{UCI: "e7e5", Probability: 1}}}, nil
	}))
	s.send(t, "uci")
	for _, prefix := range []string{"id name", "id author", "option name EloSelf", "option name EloOpponent", "uciok"} {
		s.expect(t, prefix)
	}
	s.send(t, "unknown command")
	s.send(t, "setoption name eloself value 600")
	s.send(t, "setoption name EloOpponent value 800")
	s.send(t, "setoption name EloSelf value -1")
	s.expect(t, "info string rating")
	s.send(t, "position startpos moves e2e4")
	s.send(t, "go infinite")
	select {
	case <-called:
	case <-time.After(5 * time.Second):
		t.Fatal("inference did not start")
	}
	s.send(t, "isready")
	s.expect(t, "readyok")
	s.send(t, "stop")
	s.send(t, "isready")
	s.expect(t, "readyok")
	// Quit must not wait for the blocked model.
	s.send(t, "quit")
	select {
	case err := <-s.end:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("quit blocked on inference")
	}
}

func TestInfiniteAndReset(t *testing.T) {
	s := startSession(t, predictFunc(func(h []string, self, opponent int) (*maia3.Prediction, error) {
		if len(h) != 1 || h[0] != maia3.StartFEN {
			t.Errorf("new game did not reset history: %v", h)
		}
		return &maia3.Prediction{Moves: []maia3.Move{{UCI: "e2e4", Probability: 1}}}, nil
	}))
	s.send(t, "position startpos moves e2e4")
	s.send(t, "ucinewgame")
	s.send(t, "go infinite")
	s.send(t, "isready")
	s.expect(t, "readyok") // No bestmove until stop, even if inference finished.
	s.send(t, "stop")
	s.expect(t, "bestmove e2e4")
	s.send(t, "position startpos moves e2e5")
	s.expect(t, "info string invalid position:")
	s.send(t, "go")
	s.expect(t, "info string set a valid position")
	s.expect(t, "bestmove 0000")
	s.send(t, "position startpos")
	s.send(t, "go movetime 100 wtime 5000 depth 1")
	s.expect(t, "bestmove e2e4")
	s.send(t, "quit")
	if err := <-s.end; err != nil {
		t.Fatal(err)
	}
}

func TestStopDuringInference(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	// Always release the worker, including when a protocol assertion fails.
	defer func() {
		select {
		case <-release:
		default:
			close(release)
		}
	}()
	s := startSession(t, predictFunc(func([]string, int, int) (*maia3.Prediction, error) {
		close(started)
		<-release
		return &maia3.Prediction{Moves: []maia3.Move{{UCI: "e2e4", Probability: 1}}}, nil
	}))
	s.send(t, "go infinite")
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("inference did not start")
	}
	s.send(t, "stop")
	s.send(t, "isready")
	s.expect(t, "readyok")
	close(release)
	s.expect(t, "bestmove e2e4")
	s.send(t, "isready")
	s.expect(t, "readyok") // stop produces exactly one bestmove.
	s.send(t, "quit")
	if err := <-s.end; err != nil {
		t.Fatal(err)
	}
}

func TestIOErrors(t *testing.T) {
	if err := Run(context.Background(), strings.NewReader(""), io.Discard, nil); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), strings.NewReader(strings.Repeat("x", 1024*1024+1)), io.Discard, nil); err == nil {
		t.Fatal("expected scanner error")
	}
	reader, writer := io.Pipe()
	reader.Close()
	defer writer.Close()
	if err := Run(context.Background(), strings.NewReader("isready\n"), writer, nil); err == nil {
		t.Fatal("expected output error")
	}
}
