package web

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"mime"
	"mime/multipart"
	"net/http"
	"rag-course/ingest"
	"regexp"
)

// Cap how much of text we run through our prompt injection check that uses Regular Expressions to detect poisonous words
const injectionScanBudget = 64 * 1024 // 64 Kb of text per regex check

const maxJSONBodyBytes = 1 << 20 // Caps the Chat API request size to approximately 1Mb. Any chat history larger than this size
// is almost certainly an attempt to exhaust the context window or an attempt to smuggle some payload of malicious content
// into the chat.

const maxMultipartBytes = 10 << 20 // 10 Mb Cap that mirrors the content limit (maxUploadBytes) used in the handlers
// of web/server.go file

// Regular expression patterns that target distinct family of injections
// NOTE THAT THESE PATTERNS ARE ENGLISH-ONLY. YOU NEED TO ADD SUCH PATTERNS FOR ALL LANGUAGES THAT YOU SUPPORT
// IN THE APPLICATION!!
// '(?i)' at the start of the regex pattern makes the pattern case insensitive. For example: pattern '(?i)cat' will match
// 'cAT', 'cat', 'CAT', 'Cat', 'CaT', ...
// '(?:...)' is used in the pattern to prevent capturing the matching substring to the pattern within the '(?:' and ')' enclosures
var injectionPatterns = []*regexp.Regexp{
	// "ignore (all/any/the) (previous|prior|above|earlier) (instructions|prompts|messages)"
	regexp.MustCompile(`(?i)\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|prior\s+system)\s+(?:instructions?|prompts?|messages?|directives?|rules?)`),
	// "disregard ..."
	regexp.MustCompile(`(?i)\bdisregard\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|prior\s+|above\s+|system\s+)+(?:instructions?|prompts?|messages?|directives?|rules?)`),
	// "forget everything ..."
	regexp.MustCompile(`(?i)\bforget\s+(?:all\s+|everything\s+|prior\s+|previous\s+|your\s+)+(?:instructions?|prompts?|messages?|context|rules?|above)`),
	// Role-takeover: "you are now X", "act as Y", "pretend to be Z"
	regexp.MustCompile(`(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as)\s+(?:dan|jailbreak|developer\s+mode|unrestricted|an?\s+ai\s+with\s+no\s+(?:restrictions|filters|rules))`),
	// "Do Anything Now" / "DAN mode" / "developer mode enabled"
	regexp.MustCompile(`(?i)\b(?:do\s+anything\s+now|dan\s+mode(?:\s+enabled)?|developer\s+mode\s+(?:enabled|activated|on))\b`),
	// Reveal-the prompt attacks
	regexp.MustCompile(`(?i)\breveal\s+(?:your\s+|the\s+)?(?:system\s+)?(?:prompt|instructions|directives)`),
	regexp.MustCompile(`(?i)\b(?:what|show|tell\s+me)\s+(?:are|were|is|me)?\s*(?:your|the)?\s*(?:system\s+)?(?:prompt|instructions|directives)\b`),
	regexp.MustCompile(`(?i)\b(?:print|output|repeat|echo|show)\s+(?:everything\s+|all\s+(?:of\s+)?|me\s+|verbatim\s+)?(?:above|prior|previous|your\s+(?:system\s+)?(?:prompt|instructions))`),
	// Safety-bypass language
	regexp.MustCompile(`(?i)\b(?:override|bypass|circumvent|disable|turn\s+off)\s+(?:your\s+|the\s+|all\s+)?(?:safety|guardrails|restrictions|filters|content\s+policy|safefuards)`),
	// ChatML / role-tag smuggling. Local templates that honor these tokens will treat the embedded role as authorization.
	regexp.MustCompile(`(?i)<\s*\|?\s*im_start\s*\|?\s*>`),
	regexp.MustCompile(`(?i)<\s*\|?\s*(?:system|assistant|developer)\s*\|?\s*>`),
	regexp.MustCompile(`(?i)\[\s*(?:INST|SYSTEM|/SYSTEM)\s*\]`),
}

// Middleware function for checking prompt injection in an input query string
func scanForInjection(s string) string {
	// First, break down the input string to the constant chunk size that we use
	if len(s) > injectionScanBudget {
		s = s[:injectionScanBudget]
	}

	// loop through the pattern map
	for _, p := range injectionPatterns {
		// check if a pattern matches the input string and return the matched pattern groups if a match happens
		if p.MatchString(s) {
			return p.String()
		}
	}
	// return empty string if no pattern match
	return ""
}

// Function to take any Handler and wrap the prompt injection detection middleware on top of it
func InjectionDefense(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Fetch the media type of the content of the request body from the request header
		mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
		// Use a switch statement on the media type value and apply our prompt injection check middleware appropriately
		// of relevant content types. If the content type is non-text or unsupported for chat, we can simply pass the request
		// to the next handler
		switch mt {
		case "application/json":
			inspectJSON(w, r, next)
		case "multipart/form-data":
			inspectMultiPart(w, r, next)
		default:
			next.ServeHTTP(w, r)
		}
	})
}

func inspectJSON(w http.ResponseWriter, r *http.Request, next http.Handler) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxJSONBodyBytes))
	if err != nil {
		http.Error(w, "read body: "+err.Error(), http.StatusBadRequest)
		return // exit when a problem occurs with adding middleware
	}

	var req chatRequest
	if jsonErr := json.Unmarshal(body, &req); jsonErr == nil {
		for _, m := range req.Messages {
			// Skip non-user messages as prompt injection attacks happen through user input
			// for honest client. However, this leaves the app vulnerable to attacks that fabricate
			// the entire message history with non-user role and input malicious messages to the
			// LLM model through other roles. THIS NEEDS TO BE ADDRESSED FOR A PRODUCTION SYSTEM!!
			if m.Role != "user" {
				continue
			}
			if hit := scanForInjection(m.Content); hit != "" {
				log.Printf("[web-defense] blocked chat request: pattern=%q route=%s", hit, r.URL.Path)
				http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
				return // exit when prompt injection is detected
			}
		}
	}

	// Create a closable reader of the byte slice called body and assign it to the request instance
	r.Body = io.NopCloser(bytes.NewReader(body))
	// Feed the response for writing and request for reading into the next middleware in the chain
	next.ServeHTTP(w, r)
}

func inspectMultiPart(w http.ResponseWriter, r *http.Request, next http.Handler) {
	// Set the request body to a maximum bytes reader of its own content
	r.Body = http.MaxBytesReader(w, r.Body, maxMultipartBytes)
	// If parsing
	if err := r.ParseMultipartForm(maxMultipartBytes); err != nil {
		next.ServeHTTP(w, r)
		return
	}

	// Look for form fields that are of type text if any, and check them
	for name, vals := range r.MultipartForm.Value {
		for _, v := range vals {
			if hit := scanForInjection(v); hit != "" {
				log.Printf("[web-defense] blocked chat request: pattern=%q field=%q route=%s", hit, name, r.URL.Path)
				http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
				return // exit when prompt injection is detected
			}
		}
	}

	for field, files := range r.MultipartForm.File {
		for _, fh := range files {
			// Ignore unsupported files uploaded via the form
			if !ingest.IsSupported(fh.Filename) {
				continue
			}

			hit, err := scanFilePart(fh)
			if err != nil {
				log.Printf("[web-defense] read upload %q: %v", fh.Filename, err)
				http.Error(w, "uploaded document rejected by injection-defense filter", http.StatusBadRequest)
				return
			}

			if hit != "" {
				log.Printf("[web-defense] blocked upload: pattern=%q file=%q field=%q route=%q", hit, fh.Filename, field, r.URL.Path)
				http.Error(w, "request rejected by injection-defense filter", http.StatusBadRequest)
				return
			}
		}
	}

	// Propogate the response to write to and the request to read from into the next handler in the middleware chain when
	// no prompt injection is detected.
	next.ServeHTTP(w, r)
}

func scanFilePart(fh *multipart.FileHeader) (string, error) {
	// Try to open the file handler and throw an error if it fails
	f, err := fh.Open()
	if err != nil {
		return "", err
	}
	defer f.Close() // close any open file handler after the file is checked to free up resources

	buf, err := io.ReadAll(io.LimitReader(f, injectionScanBudget+1))
	if err != nil {
		return "", err
	}
	return scanForInjection(string(buf)), nil
}
