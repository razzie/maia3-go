package httpapi

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	maia3 "maia3-go"
)

type predictFunc func(string, int, int) (*maia3.Prediction, error)

func (f predictFunc) Predict(fen string, self, opponent int) (*maia3.Prediction, error) {
	return f(fen, self, opponent)
}

type historyPredictor struct{ history []string }

func (*historyPredictor) Predict(string, int, int) (*maia3.Prediction, error) {
	return nil, errors.New("expected history")
}
func (p *historyPredictor) PredictWithHistory(fens []string, self, opponent int) (*maia3.Prediction, error) {
	p.history = slices.Clone(fens)
	return &maia3.Prediction{}, nil
}

func TestHistoryRequests(t *testing.T) {
	model := &historyPredictor{}
	handler := New(model)
	body := `{"fen":"current","history":["oldest","previous"],"elo_self":600,"elo_opponent":800}`
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest("POST", "/predict", strings.NewReader(body)))
	if recorder.Code != 200 || !slices.Equal(model.history, []string{"oldest", "previous", "current"}) {
		t.Fatalf("history request: %d %v", recorder.Code, model.history)
	}
	tooLong, _ := json.Marshal(map[string]any{"fen": "current", "history": make([]string, 8)})
	recorder = httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest("POST", "/predict", strings.NewReader(string(tooLong))))
	if recorder.Code != 400 {
		t.Fatal("accepted more than seven previous positions")
	}
}

func (f predictFunc) PredictWithHistory(history []string, self, opponent int) (*maia3.Prediction, error) {
	return f(history[len(history)-1], self, opponent)
}

func TestRequests(t *testing.T) {
	handler := New(predictFunc(func(fen string, self, opponent int) (*maia3.Prediction, error) {
		if fen != maia3.StartFEN {
			return nil, errors.New("invalid FEN")
		}
		if self != 1500 || opponent != 1500 {
			t.Errorf("wrong default ratings: %d/%d", self, opponent)
		}
		return &maia3.Prediction{Moves: []maia3.Move{{UCI: "e2e4", Probability: 1}}}, nil
	}))
	for _, tc := range []struct {
		method, path, body string
		status             int
	}{
		{"GET", "/healthz", "", 200},
		{"POST", "/predict", `{"fen":"` + maia3.StartFEN + `"}`, 200},
		{"POST", "/predict", `{"fen":"invalid"}`, 400},
		{"POST", "/predict", `{`, 400},
		{"POST", "/predict", `{"unknown":true}`, 400},
		{"POST", "/predict", `{} {}`, 400},
		{"POST", "/predict", `{"elo_self":1.5}`, 400},
		{"POST", "/predict", strings.Repeat("x", 4097), 400},
		{"GET", "/predict", "", 405},
	} {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
		if recorder.Code != tc.status {
			t.Errorf("%s %s %q: got %d, want %d", tc.method, tc.path, tc.body[:min(len(tc.body), 80)], recorder.Code, tc.status)
		}
		if tc.status != http.StatusMethodNotAllowed && recorder.Header().Get("Content-Type") != "application/json" {
			t.Error("response is not JSON")
		}
	}
}

func TestBusy(t *testing.T) {
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	handler := New(predictFunc(func(string, int, int) (*maia3.Prediction, error) {
		close(started)
		<-release
		return &maia3.Prediction{}, nil
	}))
	defer func() { close(release); <-done }()
	go func() {
		defer close(done)
		handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("POST", "/predict", strings.NewReader(`{}`)))
	}()
	<-started
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest("POST", "/predict", strings.NewReader(`{}`)))
	if recorder.Code != http.StatusServiceUnavailable || recorder.Header().Get("Retry-After") != "1" {
		t.Fatal("concurrent inference was not rejected")
	}
}
