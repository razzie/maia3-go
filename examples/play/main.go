// Play as White against Maia3 using the public library API.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	maia3 "maia3-go"

	"github.com/notnil/chess"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	filename := flag.String("model", "models/maia3-5m.pt", "local Maia3 checkpoint")
	botElo := flag.Int("bot-elo", 600, "bot rating conditioning input, continuous from 0 to 5000")
	humanElo := flag.Int("human-elo", 1000, "your approximate rating")
	temperature := flag.Float64("temperature", 1, "sampling temperature (>1 flattens; 0 defaults to 1)")
	topK := flag.Int("top-k", 0, "sample only the top K moves (0 keeps all)")
	topP := flag.Float64("top-p", 1, "nucleus threshold after temperature and top-k (0 or 1 keeps all)")
	flag.Parse()
	if flag.NArg() != 0 || *botElo < 0 || *humanElo < 0 {
		return fmt.Errorf("expected flags with non-negative ratings")
	}
	model, err := maia3.Load(*filename)
	if err != nil {
		return err
	}
	game := chess.NewGame(chess.UseNotation(chess.UCINotation{}))
	input := bufio.NewScanner(os.Stdin)
	fmt.Printf("You are White. Maia3 is Black (rating input %d).\n", *botElo)
	fmt.Println("Enter UCI moves such as e2e4 or e7e8q; type quit to exit.")
	fmt.Println("Rating inputs condition human move predictions; they are not measured bot ratings.")
	history := []string{game.Position().String()}
	options := maia3.SamplingOptions{Temperature: *temperature, TopK: *topK, TopP: *topP}
	for game.Outcome() == chess.NoOutcome {
		fmt.Print(game.Position().Board().Draw())
		if game.Position().Turn() == chess.White {
			fmt.Print("Your move: ")
			if !input.Scan() {
				return input.Err()
			}
			move := strings.TrimSpace(input.Text())
			if move == "quit" {
				return nil
			}
			if err := game.MoveStr(move); err != nil {
				fmt.Printf("Invalid move: %v\n", err)
			} else {
				history = append(history, game.Position().String())
			}
			continue
		}
		prediction, err := model.PredictWithHistory(history, *botElo, *humanElo)
		if err != nil {
			return err
		}
		move, err := prediction.SampleWithOptions(options)
		if err != nil {
			return err
		}
		if err := game.MoveStr(move.UCI); err != nil {
			return err
		}
		history = append(history, game.Position().String())
		fmt.Printf("Maia plays %s\n", move.UCI)
	}
	fmt.Print(game.Position().Board().Draw())
	fmt.Printf("Game over: %s\n", game.Outcome())
	return nil
}
