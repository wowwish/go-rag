package rag

import (
	"fmt"
	"rag-course/vector"
	"strings"
)

// Package retrieved chunks into the text block for our chat

const contextPreamble = `Use the following excerpts from the document collection to answer question.
Cite sources by filename when you draw from them. If the excerpts do not address the question, say so
before answering from general knowledge.`

const unknownSource = "{unknown source}" // Used for information from unknown sources

// function to package retrieved chunks from vector store into a single text block for pre-pending with user query
func formatContext(hits []vector.Result) string {
	if len(hits) == 0 {
		return ""
	}

	var sb strings.Builder
	sb.WriteString(contextPreamble)
	sb.WriteString("\n\n-----Excerpts-----\n\n")

	for i, h := range hits {
		source := h.Metadata["source"]
		if source == "" {
			source = unknownSource
		}

		// If the embedding is for an image, we provide the image file path along with the text chunk content for the image
		// and the system prompt file used has instructions to the LLM Model to render the image file as markdown in its response
		// so that it will be displayed in the UI as an image. We have created a virtual file server on top of the local server
		// path for this purpose.
		// The system prompt instructs the LLM model to exactly match the "[image: <path>]" pattern in the text chunk
		// that were top hits of the user query and produce the given image path using markdown in the response to be rendered in UI.
		if h.Metadata["type"] == "image" && h.Metadata["image_path"] != "" {
			fmt.Fprintf(&sb, "[%d] Source: %s [image: %s] (similarity %.2f)\n%s\n\n",
				i+1, source, h.Metadata["image_path"], h.Score, h.Content)
			continue
		}

		fmt.Fprintf(&sb, "[%d] Source: %s (similarity %.2f)\n%s\n\n", i+1, source, h.Score, h.Content)
	}

	return strings.TrimSpace(sb.String())
}
