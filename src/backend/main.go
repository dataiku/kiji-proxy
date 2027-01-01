package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/dataiku/kiji-proxy/src/backend/config"
	"github.com/dataiku/kiji-proxy/src/backend/paths"
	"github.com/dataiku/kiji-proxy/src/backend/server"
	"github.com/dataiku/kiji-proxy/src/backend/telemetry"
	"github.com/joho/godotenv"
)

const TRUE = "true"

// version is set by ldflags during build
var version = "dev"

func main() {
	// Handle version flag
	versionFlag := flag.Bool("version", false, "Print version and exit")
	versionFlagShort := flag.Bool("v", false, "Print version and exit")

	// Check for config file path from command-line flag
	configPath := flag.String("config", "", "Path to JSON config file")
	flag.Parse()

	// Print version if requested
	if *versionFlag || *versionFlagShort {
		log.Printf("Dataiku's Kiji Privacy Proxy version %s", version)
		os.Exit(0)
	}

	if err := checkSudo(runtime.GOOS, os.Geteuid(), os.Getenv("SUDO_USER")); err != nil {
		log.Fatalf("Fatal error: %v", err)
	}

	// Load .env file if it exists
	// Try loading from current directory and workspace root
	if err := godotenv.Load(); err == nil {
		log.Println("Loaded .env file from current directory")
	} else if err := godotenv.Load(".env"); err == nil {
		log.Println("Loaded .env file from .env path")
	} else {
		log.Printf("Note: .env file not found or could not be loaded: %v", err)
	}

	// Initialize telemetry (error/crash reporting). Opt-in: nothing is sent
	// unless KIJI_TELEMETRY_ENABLED=true. The desktop app forwards the user's
	// Settings choice through this env var; server deployments set it directly.
	environment := "production"
	if os.Getenv("NODE_ENV") == "development" {
		environment = "development"
	}
	telemetry.Init(os.Getenv("KIJI_TELEMETRY_ENABLED") == TRUE, environment, version)

	// Run main logic
	if err := run(configPath); err != nil {
		log.Printf("Fatal error: %v", err)
		telemetry.CaptureException(err)
		telemetry.Flush(2 * time.Second)
		os.Exit(1)
	}
}

// checkSudo refuses to run through sudo on macOS. sudo keeps the user's HOME
// there, so root would own the files Kiji creates in their data folder, and the
// desktop app could no longer use them.
func checkSudo(goos string, euid int, sudoUser string) error {
	if goos != "darwin" || euid != 0 || sudoUser == "" {
		return nil
	}
	return errors.New(`don't start Kiji with sudo. It doesn't need it on macOS, and root would own the files in your data folder.
Start it again without sudo. If that fails because of an earlier run with sudo, give the files back to your account first:
    sudo chown -R "$USER" "$HOME/Library/Application Support/Kiji Privacy Proxy"`)
}

func run(configPath *string) error {
	// Report an unhandled panic in the main goroutine to telemetry (if enabled)
	// before it crashes the process. Re-panics to preserve the original behavior.
	defer telemetry.Recover()

	// Log version at startup with banner
	log.Println("================================================================================")
	log.Printf("🚀 Starting Dataiku's Kiji Privacy Proxy v%s", version)
	log.Println("================================================================================")

	// Load and validate configuration
	cfg := config.DefaultConfig()

	if *configPath != "" {
		if err := loadConfigFromFile(*configPath, cfg); err != nil {
			return err
		}
	}
	loadConfigFromEnv(cfg)
	expandConfigPaths(cfg)

	if err := cfg.ValidateConfig(); err != nil {
		return err
	}

	// Create and start server
	var srv *server.Server
	var err error

	// Check if we're in development mode (using config file)
	// In development, use file system; in production, use embedded files
	// Debug: Print current working directory and environment
	if cwd, err := os.Getwd(); err == nil {
		log.Printf("Current working directory: %s", cwd)
	}
	log.Printf("ONNXRUNTIME_SHARED_LIBRARY_PATH: %s", os.Getenv("ONNXRUNTIME_SHARED_LIBRARY_PATH"))

	// Debug: Check whether the resolved model directory contains the expected ONNX file
	resolvedModelDir := cfg.ResolveModelDirectory()
	resolvedModelPath := filepath.Join(resolvedModelDir, "model.onnx")
	if _, err := os.Stat(resolvedModelPath); err == nil {
		log.Printf("Found model file at resolved path: %s", resolvedModelPath)
	} else {
		log.Printf("Model file NOT found at resolved path: %s (error: %v)", resolvedModelPath, err)
	}

	if *configPath != "" {
		// Development mode - use file system
		srv, err = server.NewServer(cfg, version)
		if err != nil {
			return fmt.Errorf("failed to create server: %w", err)
		}
		log.Println("Using file system UI and model files (development mode)")
	} else {
		// Production mode - use embedded files
		var packagedDir, dataDir string
		if embeddedModelDir != "" {
			dataDir = filepath.Join(paths.AppDataDir(), embeddedModelDir)
			if exe, err := os.Executable(); err == nil {
				packagedDir = filepath.Join(filepath.Dir(exe), embeddedModelDir)
			}
		}
		modelDir, err := prepareEmbeddedModel(modelFiles, packagedDir, dataDir)
		if err != nil && embeddedModelDir != "" && cfg.ONNXModelDirectory == "" {
			// This binary ships its model. Starting without it would leave only
			// the pattern-based detectors running.
			return fmt.Errorf("extract embedded model: %w", err)
		}
		if err != nil {
			log.Printf("Warning: Failed to extract model files: %v", err)
			log.Println("Falling back to file system model files")
		} else {
			log.Println("Model files extracted successfully")
			extractedModelPath := filepath.Join(modelDir, "model.onnx")
			if _, err := os.Stat(extractedModelPath); err == nil {
				log.Printf("✅ Extracted model file verified at: %s", extractedModelPath)
			} else {
				log.Printf("❌ Extracted model file NOT found at: %s (error: %v)", extractedModelPath, err)
			}
			// Pin runtime config to the directory we just prepared so the
			// ModelManager loads the embedded variant rather than whatever the
			// (possibly empty) ONNXModelDirectory defaults to.
			cfg.ONNXModelDirectory = modelDir
			cfg.EmbeddedModel = true
		}

		srv, err = server.NewServerWithEmbedded(cfg, uiFiles, modelFiles, version)
		if err != nil {
			return fmt.Errorf("failed to create server with embedded files: %w", err)
		}
		log.Println("Using embedded UI and model files (production mode)")
	}

	// Start server with error handling
	srv.StartWithErrorHandling()
	return nil
}

// loadConfigFromFile loads configuration from a JSON file
func loadConfigFromFile(path string, cfg *config.Config) error {
	// #nosec G304 - Config file path is controlled by application, not user input
	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open config file: %w", err)
	}
	defer func() {
		if err := file.Close(); err != nil {
			log.Printf("Failed to close config file: %v", err)
		}
	}()

	decoder := json.NewDecoder(file)
	if err := decoder.Decode(cfg); err != nil {
		return fmt.Errorf("decode config file: %w", err)
	}
	if err := decoder.Decode(new(interface{})); err != io.EOF {
		if err != nil {
			var syntax *json.SyntaxError
			if errors.As(err, &syntax) {
				return fmt.Errorf("decode trailing config content at byte %d: %w", syntax.Offset, err)
			}
			return fmt.Errorf("decode trailing config content: %w", err)
		}
		return fmt.Errorf("config file must contain exactly one JSON object")
	}
	return nil
}

// expandConfigPaths normalizes all path-bearing fields on the config in place,
// expanding a leading ~ to the user's home directory. Go's os.MkdirAll /
// os.WriteFile do not expand ~ themselves, so without this any "~/..." value
// loaded from JSON or env would be created as a literal "~/" folder in CWD.
func expandConfigPaths(cfg *config.Config) {
	cfg.ONNXModelPath = expandPath(cfg.ONNXModelPath)
	cfg.TokenizerPath = expandPath(cfg.TokenizerPath)
	cfg.ONNXModelDirectory = expandPath(cfg.ONNXModelDirectory)
	cfg.UIPath = expandPath(cfg.UIPath)
	cfg.UnixSocketPath = expandPath(cfg.UnixSocketPath)
	cfg.Database.Path = expandPath(cfg.Database.Path)
	cfg.Proxy.CAPath = expandPath(cfg.Proxy.CAPath)
	cfg.Proxy.KeyPath = expandPath(cfg.Proxy.KeyPath)
}

// loadConfigFromEnv loads configuration from environment variables
func loadConfigFromEnv(cfg *config.Config) {
	loadDatabaseConfig(cfg)
	loadApplicationConfig(cfg)
	loadLoggingConfig(cfg)
	loadProxyConfig(cfg)
}

// loadDatabaseConfig loads database configuration from environment variables
func loadDatabaseConfig(cfg *config.Config) {
	if dbPath := os.Getenv("DB_PATH"); dbPath != "" {
		cfg.Database.Path = dbPath
	}

	if cleanupHours := os.Getenv("DB_CLEANUP_HOURS"); cleanupHours != "" {
		if hours, err := strconv.Atoi(cleanupHours); err == nil {
			cfg.Database.CleanupHours = hours
		}
	}
}

// loadApplicationConfig loads application configuration from environment variables
func loadApplicationConfig(cfg *config.Config) {
	if proxyPort := os.Getenv("PROXY_PORT"); proxyPort != "" {
		cfg.ProxyPort = proxyPort
	}
	if listenHost := os.Getenv("KIJI_LISTEN_HOST"); listenHost != "" {
		cfg.ListenHost = listenHost
	}
	if trusted := os.Getenv("KIJI_TRUSTED_PROXIES"); trusted != "" {
		// Comma-separated IPs/CIDRs; validated (and empty entries dropped) when
		// the server is built.
		cfg.TrustedProxies = strings.Split(trusted, ",")
		log.Printf("Trusting X-Forwarded-For from: %s", trusted)
	}
	if socketPath := os.Getenv("PROXY_UNIX_SOCKET_PATH"); socketPath != "" {
		cfg.UnixSocketPath = socketPath
	}
	if serveUI := os.Getenv("KIJI_SERVE_UI"); serveUI != "" {
		cfg.ServeUI = serveUI == TRUE
	}

	// HTTP Basic Auth for the admin UI + /api/* admin endpoints (server deploys).
	// Opt-in: auth turns on once a username AND password are set. KIJI_BASIC_AUTH_ENABLED
	// is a kill switch (set it to anything other than "true" to force auth off).
	if v := os.Getenv("KIJI_BASIC_AUTH_ENABLED"); v != "" {
		cfg.BasicAuth.Enabled = v == TRUE
	}
	if v := os.Getenv("KIJI_BASIC_AUTH_USERNAME"); v != "" {
		cfg.BasicAuth.Username = v
	}
	if v := os.Getenv("KIJI_BASIC_AUTH_PASSWORD"); v != "" {
		cfg.BasicAuth.Password = v
	}
	// Always report the Basic Auth status at startup so operators get feedback
	// (e.g. a typo'd env var name shows up as "disabled"). Credentials are never
	// printed — only whether they are set and their length, to help catch a stray
	// space/newline without exposing the secret.
	switch {
	case cfg.BasicAuth.Active():
		log.Printf("HTTP Basic Auth ENABLED for UI and /api/* admin endpoints (username set: yes [%d chars], password set: yes [%d chars])",
			len(cfg.BasicAuth.Username), len(cfg.BasicAuth.Password))
	case !cfg.BasicAuth.Enabled:
		log.Printf("HTTP Basic Auth disabled (KIJI_BASIC_AUTH_ENABLED is not \"true\")")
	default:
		log.Printf("HTTP Basic Auth NOT active — username set: %t, password set: %t. Set BOTH KIJI_BASIC_AUTH_USERNAME and KIJI_BASIC_AUTH_PASSWORD to enable",
			cfg.BasicAuth.Username != "", cfg.BasicAuth.Password != "")
	}

	// Override OpenAI provider config with environment variables
	if openAIURL := os.Getenv("OPENAI_BASE_URL"); openAIURL != "" {
		cfg.Providers.OpenAIProviderConfig.APIDomain = openAIURL
	}
	if openAIApiKey := os.Getenv("OPENAI_API_KEY"); openAIApiKey != "" {
		cfg.Providers.OpenAIProviderConfig.APIKey = openAIApiKey
		log.Printf("Loaded OPENAI_API_KEY from environment (length: %d)", len(openAIApiKey))
	} else {
		log.Printf("Warning: OPENAI_API_KEY is empty or not set")
	}

	// Override Anthropic provider config with environment variables
	if anthropicURL := os.Getenv("ANTHROPIC_BASE_URL"); anthropicURL != "" {
		cfg.Providers.AnthropicProviderConfig.APIDomain = anthropicURL
	}
	if anthropicApiKey := os.Getenv("ANTHROPIC_API_KEY"); anthropicApiKey != "" {
		cfg.Providers.AnthropicProviderConfig.APIKey = anthropicApiKey
		log.Printf("Loaded ANTHROPIC_API_KEY from environment (length: %d)", len(anthropicApiKey))
	} else {
		log.Printf("Warning: ANTHROPIC_API_KEY is empty or not set")
	}

	// Override Gemini provider config with environment variables
	if geminiURL := os.Getenv("GEMINI_BASE_URL"); geminiURL != "" {
		cfg.Providers.GeminiProviderConfig.APIDomain = geminiURL
	}
	if geminiApiKey := os.Getenv("GEMINI_API_KEY"); geminiApiKey != "" {
		cfg.Providers.GeminiProviderConfig.APIKey = geminiApiKey
		log.Printf("Loaded GEMINI_API_KEY from environment (length: %d)", len(geminiApiKey))
	} else {
		log.Printf("Warning: GEMINI_API_KEY is empty or not set")
	}

	// Override Mistral provider config with environment variables
	if mistralURL := os.Getenv("MISTRAL_BASE_URL"); mistralURL != "" {
		cfg.Providers.MistralProviderConfig.APIDomain = mistralURL
	}
	if mistralApiKey := os.Getenv("MISTRAL_API_KEY"); mistralApiKey != "" {
		cfg.Providers.MistralProviderConfig.APIKey = mistralApiKey
		log.Printf("Loaded MISTRAL_API_KEY from environment (length: %d)", len(mistralApiKey))
	} else {
		log.Printf("Warning: MISTRAL_API_KEY is empty or not set")
	}

	// Override Custom provider config with environment variables
	if customURL := os.Getenv("CUSTOM_BASE_URL"); customURL != "" {
		cfg.Providers.CustomProviderConfig.APIDomain = customURL
	}
	if customApiKey := os.Getenv("CUSTOM_API_KEY"); customApiKey != "" {
		cfg.Providers.CustomProviderConfig.APIKey = customApiKey
		log.Printf("Loaded CUSTOM_API_KEY from environment (length: %d)", len(customApiKey))
	} else {
		log.Printf("Warning: CUSTOM_API_KEY is empty or not set")
	}

	if variant := os.Getenv("MODEL_VARIANT"); variant != "" {
		cfg.ModelVariant = variant
		log.Printf("Loaded MODEL_VARIANT from environment: %s", variant)
	}

	if modelDir := os.Getenv("ONNX_MODEL_DIRECTORY"); modelDir != "" {
		cfg.ONNXModelDirectory = modelDir
		log.Printf("Loaded ONNX_MODEL_DIRECTORY from environment: %s (overrides MODEL_VARIANT)", modelDir)
	}
}

// loadLoggingConfig loads logging configuration from environment variables
func loadLoggingConfig(cfg *config.Config) {
	if logPIIChanges := os.Getenv("LOG_PII_CHANGES"); logPIIChanges != "" {
		cfg.Logging.LogPIIChanges = logPIIChanges == TRUE
	}

	if logVerbose := os.Getenv("LOG_VERBOSE"); logVerbose != "" {
		cfg.Logging.LogVerbose = logVerbose == TRUE
	}

	if logRequests := os.Getenv("LOG_REQUESTS"); logRequests != "" {
		cfg.Logging.LogRequests = logRequests == TRUE
	}

	if logResponses := os.Getenv("LOG_RESPONSES"); logResponses != "" {
		cfg.Logging.LogResponses = logResponses == TRUE
	}
}

// loadProxyConfig loads transparent proxy configuration from environment variables
func loadProxyConfig(cfg *config.Config) {
	if transparentEnabled := os.Getenv("TRANSPARENT_PROXY_ENABLED"); transparentEnabled != "" {
		cfg.Proxy.TransparentEnabled = transparentEnabled == TRUE
	}

	if proxyPort := os.Getenv("TRANSPARENT_PROXY_PORT"); proxyPort != "" {
		cfg.Proxy.ProxyPort = proxyPort
	}

	if caPath := os.Getenv("TRANSPARENT_PROXY_CA_PATH"); caPath != "" {
		cfg.Proxy.CAPath = expandPath(caPath)
	}

	if keyPath := os.Getenv("TRANSPARENT_PROXY_KEY_PATH"); keyPath != "" {
		cfg.Proxy.KeyPath = expandPath(keyPath)
	}

	// Desktop toggle. Distinct from TRANSPARENT_PROXY_ENABLED, which controls
	// whether the proxy exists at all. An explicit false here leaves the
	// proxy in place (so the switch can turn it on later) but starts it inactive.
	if desktop := os.Getenv("KIJI_DESKTOP_TRANSPARENT_PROXY"); desktop != "" {
		on := desktop == TRUE
		cfg.Proxy.DesktopActive = &on
	}
}

// expandPath expands ~ to the user's home directory
func expandPath(path string) string {
	if path == "" {
		return path
	}

	// If path starts with ~/, replace with home directory
	if strings.HasPrefix(path, "~/") {
		homeDir, err := os.UserHomeDir()
		if err != nil {
			log.Printf("⚠️  Failed to get home directory: %v", err)
			return path
		}
		return filepath.Join(homeDir, path[2:])
	}

	// If path is exactly ~, return home directory
	if path == "~" {
		homeDir, err := os.UserHomeDir()
		if err != nil {
			log.Printf("⚠️  Failed to get home directory: %v", err)
			return path
		}
		return homeDir
	}

	// Otherwise, return path as-is
	return path
}
