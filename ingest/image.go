package ingest

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"rag-course/llm"
	"rag-course/vector"
	"strconv"
	"strings"
	"time"
)

const ImagePathPrefix = "/image/"

var imageExtensions = map[string]bool{
	".png":  true,
	".jpg":  true,
	".jpeg": true,
	".webp": true,
	".gif":  true,
}

func IsImage(name string) bool {
	return imageExtensions[strings.ToLower(filepath.Ext(name))]
}

// Function to process and embedded an input image file into the vector store along with its description
func ProcessImage(ctx context.Context, name, description string, opts Options, embedder llm.Embedder, store vector.Store) (int, error) {
	if embedder == nil {
		return 0, errors.New("embedder is required")
	}

	if store == nil {
		return 0, errors.New("vector store is required")
	}

	base := filepath.Base(name) // Get the base file name from the path of the image file
	if !IsImage(base) {
		return 0, errors.New("unsupported image format")
	}

	desc := strings.TrimSpace(description)
	if desc == "" {
		return 0, errors.New("description is required")
	}

	size := opts.ChunkSize
	if size <= 0 {
		size = defaultChunkSize
	}

	overlap := opts.ChunkOverlap
	if overlap <= 0 {
		overlap = defaultChunkOverlap
	}

	chunks := chunk(desc, size, overlap) // Generate chunks with configured overlap out of the user provided descrtiption text
	// for the image.
	if len(chunks) == 0 {
		return 0, errors.New("no chunks produced")
	}

	// Generate the embedding vectors for the chunks of image description
	vectors, err := embedder.Embed(ctx, chunks)
	if err != nil {
		return 0, fmt.Errorf("embed: %w", err)
	}

	if len(vectors) != len(chunks) {
		return 0, fmt.Errorf("embed: got %d vectors for %d chunks", len(vectors), len(chunks))
	}

	// If image file with same name was updated (re-submitted), we want to delete pre-existing embeddings for the image from the
	// vector store and re-process the description + file and insert newly processed embeddings for the file.
	if err := store.DeleteBySource(ctx, base); err != nil {
		return 0, fmt.Errorf("clear previous chunks: %w", err)
	}

	ingestedAt := time.Now().UTC().Format(time.RFC3339) // Time of ingestion neccessary for metadata
	imagePath := ImagePathPrefix + base
	docs := make([]vector.Document, len(chunks))
	for i, c := range chunks {
		docs[i] = vector.Document{
			ID:      fmt.Sprintf("%s#%d", base, i),
			Content: c,
			Metadata: map[string]string{
				"source":      base,
				"type":        "image",
				"image_path":  imagePath,
				"chunk_index": strconv.Itoa(i),
				"chunks":      strconv.Itoa(len(chunks)),
				"ingested_at": ingestedAt,
			},
			Embedding: vectors[i],
		}
	}

	// Upsert the vector store with processed embeddings of the image
	if err := store.Upsert(ctx, docs); err != nil {
		return 0, err
	}

	// return length of chunks generated if succeeded
	return len(chunks), nil
}
