package maia3_test

import (
	"context"
	"fmt"

	maia3 "maia3-go"
)

func ExampleModel_Predict() {
	model, err := maia3.Load("models/maia3-5m.pt")
	if err != nil {
		fmt.Println(err)
		return
	}
	prediction, err := model.Predict(maia3.StartFEN, 600, 800)
	if err != nil {
		fmt.Println(err)
		return
	}
	move, err := prediction.Sample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(move.UCI)
}

func ExampleModel_PredictWithHistory() {
	model, err := maia3.Load("models/maia3-5m.pt")
	if err != nil {
		fmt.Println(err)
		return
	}
	prediction, err := model.PredictWithHistory([]string{
		maia3.StartFEN,
		"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
	}, 600, 800)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(prediction.WhiteExpectedScore)
}

func ExampleDownload() {
	filename, err := maia3.Download(context.Background(), "5m", "models")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(filename)
}

func ExamplePrediction_SampleWithOptions() {
	prediction := &maia3.Prediction{Moves: []maia3.Move{{UCI: "e2e4", Probability: 1}}}
	move, err := prediction.SampleWithOptions(maia3.SamplingOptions{Temperature: 2, TopK: 5, TopP: 0.85})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(move.UCI)
	// Output: e2e4
}
