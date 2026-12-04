package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	maia3 "maia3-go"
	"maia3-go/internal/httpapi"
	"maia3-go/internal/uci"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		log.Print(err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: maia3 <download|infer|serve|uci> [flags]")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	switch args[0] {
	case "download":
		kind := fs.String("type", "5m", "released model: 5m, 23m, 79m, or 3m (ablation)")
		dir := fs.String("dir", "models", "checkpoint directory")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() != 0 {
			return fmt.Errorf("unexpected positional arguments")
		}
		filename, err := maia3.Download(ctx, *kind, *dir)
		if err == nil {
			fmt.Println(filename)
		}
		return err
	case "infer", "serve", "uci":
		filename := fs.String("model", "models/maia3-5m.pt", "local Maia3 float32 .pt checkpoint")
		var fen, address *string
		var self, opponent *int
		if args[0] == "infer" {
			fen = fs.String("fen", maia3.StartFEN, "six-field FEN")
			self = fs.Int("elo-self", 1500, "rating of the side to move")
			opponent = fs.Int("elo-opponent", 1500, "opponent rating")
		} else if args[0] == "serve" {
			address = fs.String("addr", ":8080", "HTTP listen address")
		}
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() != 0 {
			return fmt.Errorf("unexpected positional arguments")
		}
		log.Printf("loading %s", *filename)
		model, err := maia3.Load(*filename)
		if err != nil {
			return err
		}
		if args[0] == "uci" {
			return uci.Run(ctx, os.Stdin, os.Stdout, model)
		}
		if args[0] == "infer" {
			result, err := model.Predict(*fen, *self, *opponent)
			if err != nil {
				return err
			}
			encoder := json.NewEncoder(os.Stdout)
			encoder.SetIndent("", "  ")
			return encoder.Encode(result)
		}
		server := &http.Server{Addr: *address, Handler: httpapi.New(model), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second, WriteTimeout: 2 * time.Minute, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 8192}
		go func() {
			<-ctx.Done()
			shutdownCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			if err := server.Shutdown(shutdownCtx); err != nil {
				log.Printf("shutdown: %v", err)
			}
		}()
		log.Printf("listening on %s", *address)
		if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	default:
		return fmt.Errorf("unknown command %q; use download, infer, serve, or uci", args[0])
	}
}
