package httpapi

import (
	"encoding/json"
	"io"
	"net/http"

	maia3 "maia3-go"
)

type Predictor interface {
	Predict(string, int, int) (*maia3.Prediction, error)
	PredictWithHistory([]string, int, int) (*maia3.Prediction, error)
}

// New limits inference to one active request to bound CPU and temporary memory.
// The loaded model itself remains shared and read-only.
func New(model Predictor) http.Handler {
	mux := http.NewServeMux()
	busy := make(chan struct{}, 1)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("POST /predict", func(w http.ResponseWriter, r *http.Request) {
		var input = struct {
			FEN         string   `json:"fen"`
			History     []string `json:"history"`
			EloSelf     int      `json:"elo_self"`
			EloOpponent int      `json:"elo_opponent"`
		}{EloSelf: 1500, EloOpponent: 1500}
		r.Body = http.MaxBytesReader(w, r.Body, 4096)
		decoder := json.NewDecoder(r.Body)
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&input); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON request: " + err.Error()})
			return
		}
		if decoder.Decode(new(any)) != io.EOF {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "expected one JSON object"})
			return
		}
		if len(input.History) > 7 {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "history must contain at most seven previous FENs; fen is the current position"})
			return
		}
		select {
		case busy <- struct{}{}:
			defer func() { <-busy }()
		default:
			w.Header().Set("Retry-After", "1")
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "inference busy; retry shortly"})
			return
		}
		var result *maia3.Prediction
		var err error
		if len(input.History) == 0 {
			result, err = model.Predict(input.FEN, input.EloSelf, input.EloOpponent)
		} else {
			result, err = model.PredictWithHistory(append(input.History, input.FEN), input.EloSelf, input.EloOpponent)
		}
		if err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, result)
	})
	return mux
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
