package ai

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/procutil"
	"github.com/AutoAsteroid/ai-media-organizer/sidecar"
)

// SidecarConfig controls how the Go backend locates Python, bootstraps uv,
// caches downloaded model weights, and manages the local FastAPI sidecar process.
type SidecarConfig struct {
	SidecarDir     string        // Directory for extracted main.py, requirements.txt, and .venv
	ToolsDir       string        // Directory where standalone uv binary is cached
	UVBaseURL      string        // Base URL for uv release archives (overridable in tests)
	PythonPath     string        // Optional explicit Python binary override
	ModelCacheDir  string        // Directory for HF_HOME / TORCH_HOME cached model weights
	Host           string        // Bind address (default 127.0.0.1)
	Port           int           // 0 = automatically allocate an ephemeral localhost port
	BatchSize      int           // Images per /embed/images request
	StartupTimeout time.Duration // Max time to wait for /health after spawning
	RequestTimeout time.Duration // HTTP request timeout for embedding/download calls
}

// ManagedSidecarDir returns the OS cache directory used to extract the embedded
// sidecar and host its uv-managed .venv for standalone releases.
func ManagedSidecarDir() string {
	configBase, err := os.UserConfigDir()
	if err != nil || configBase == "" {
		configBase = "."
	}
	return filepath.Join(configBase, "ai-media-organizer", "sidecar")
}

// DefaultSidecarConfig returns a SidecarConfig with OS-appropriate defaults.
func DefaultSidecarConfig(sidecarDir string) SidecarConfig {
	cacheBase, err := os.UserCacheDir()
	if err != nil || cacheBase == "" {
		cacheBase = os.TempDir()
	}
	if sidecarDir == "" {
		sidecarDir = ManagedSidecarDir()
	}
	return SidecarConfig{
		SidecarDir:     sidecarDir,
		ToolsDir:       filepath.Join(cacheBase, "ai-media-organizer", "tools"),
		UVBaseURL:      "https://github.com/astral-sh/uv/releases/latest/download",
		ModelCacheDir:  filepath.Join(cacheBase, "ai-media-organizer", "models"),
		Host:           "127.0.0.1",
		Port:           0,
		BatchSize:      32,
		StartupTimeout: 25 * time.Second,
		RequestTimeout: 10 * time.Minute,
	}
}

// SetupInstructions returns human-friendly steps to create sidecar/.venv and
// install required Python dependencies when missing.
func SetupInstructions(sidecarDir string) string {
	if sidecarDir == "" {
		sidecarDir = "sidecar"
	}
	if runtime.GOOS == "windows" {
		return fmt.Sprintf(
			"Python sidecar dependencies are not installed.\n"+
				"Create a virtual environment inside %s\\.venv and install requirements:\n"+
				"  cd %s\n"+
				"  python -m venv .venv\n"+
				"  .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt",
			sidecarDir, sidecarDir,
		)
	}
	return fmt.Sprintf(
		"Python sidecar dependencies are not installed.\n"+
			"Create a virtual environment inside %s/.venv and install requirements:\n"+
			"  cd %s\n"+
			"  python3 -m venv .venv\n"+
			"  ./.venv/bin/python -m pip install -r requirements.txt",
		sidecarDir, sidecarDir,
	)
}

// PythonResolution records which Python interpreter was selected and whether it came from .venv.
type PythonResolution struct {
	Path     string
	FromVenv bool
}

// ResolvePython locates the Python interpreter to run the sidecar, preferring:
// 1. Explicit override path (if provided)
// 2. sidecar/.venv (Scripts/python.exe on Windows, bin/python on POSIX)
// 3. System python3 / python on PATH
func ResolvePython(sidecarDir, override string) (PythonResolution, error) {
	if strings.TrimSpace(override) != "" {
		return PythonResolution{Path: override, FromVenv: false}, nil
	}

	if sidecarDir != "" {
		var venvCandidates []string
		if runtime.GOOS == "windows" {
			venvCandidates = []string{
				filepath.Join(sidecarDir, ".venv", "Scripts", "python.exe"),
				filepath.Join(sidecarDir, ".venv", "bin", "python.exe"), // MSYS2 / Git Bash Python
				filepath.Join(sidecarDir, ".venv", "bin", "python"),
			}
		} else {
			venvCandidates = []string{
				filepath.Join(sidecarDir, ".venv", "bin", "python"),
				filepath.Join(sidecarDir, ".venv", "bin", "python3"),
			}
		}
		for _, cand := range venvCandidates {
			if info, err := os.Stat(cand); err == nil && !info.IsDir() {
				return PythonResolution{Path: cand, FromVenv: true}, nil
			}
		}
	}

	for _, name := range []string{"python3", "python"} {
		if found, err := exec.LookPath(name); err == nil {
			return PythonResolution{Path: found, FromVenv: false}, nil
		}
	}

	return PythonResolution{}, fmt.Errorf("%w: no python interpreter found\n\n%s",
		ErrSidecarDepsMissing, SetupInstructions(sidecarDir))
}

// CheckDependencies verifies that pythonPath can import all required sidecar modules.
func CheckDependencies(ctx context.Context, pythonPath, sidecarDir string, modules ...string) error {
	if len(modules) == 0 {
		modules = []string{"fastapi", "uvicorn", "open_clip", "torch", "PIL", "sklearn"}
	}
	script := fmt.Sprintf("import %s", strings.Join(modules, ", "))
	cmd := exec.CommandContext(ctx, pythonPath, "-B", "-c", script)
	procutil.ConfigureNoWindow(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil {
		detail := strings.TrimSpace(string(out))
		if detail == "" {
			detail = err.Error()
		}
		return fmt.Errorf("%w (%s): %s\n\n%s",
			ErrSidecarDepsMissing, pythonPath, detail, SetupInstructions(sidecarDir))
	}
	return nil
}

// SidecarManager owns the lifecycle of the local Python FastAPI sidecar process.
type SidecarManager struct {
	cfg SidecarConfig

	mu      sync.Mutex
	cmd     *exec.Cmd
	client  *HTTPClient
	baseURL string
	logs    bytes.Buffer
	exitErr error
	exited  chan struct{}
}

// NewSidecarManager creates a SidecarManager for cfg.
func NewSidecarManager(cfg SidecarConfig) *SidecarManager {
	if cfg.Host == "" {
		cfg.Host = "127.0.0.1"
	}
	if cfg.StartupTimeout <= 0 {
		cfg.StartupTimeout = 25 * time.Second
	}
	return &SidecarManager{cfg: cfg}
}

// Start verifies Python dependencies, spawns uvicorn in cfg.SidecarDir, and waits
// until GET /health succeeds.
func (m *SidecarManager) Start(ctx context.Context) (*HTTPClient, error) {
	m.mu.Lock()
	if m.cmd != nil && m.client != nil {
		c := m.client
		m.mu.Unlock()
		return c, nil
	}
	m.mu.Unlock()

	if m.cfg.SidecarDir == "" {
		m.cfg.SidecarDir = ManagedSidecarDir()
	}
	absSidecarDir, err := filepath.Abs(m.cfg.SidecarDir)
	if err != nil {
		return nil, fmt.Errorf("ai: resolve sidecar dir: %w", err)
	}
	m.cfg.SidecarDir = absSidecarDir
	if err := sidecar.ExtractTo(absSidecarDir); err != nil {
		return nil, err
	}

	py, err := ResolvePython(absSidecarDir, m.cfg.PythonPath)
	if err != nil {
		return nil, err
	}
	if err := CheckDependencies(ctx, py.Path, m.cfg.SidecarDir); err != nil {
		return nil, err
	}

	port := m.cfg.Port
	if port == 0 {
		p, err := findFreePort(m.cfg.Host)
		if err != nil {
			return nil, fmt.Errorf("ai: allocate sidecar port: %w", err)
		}
		port = p
	}

	if m.cfg.ModelCacheDir != "" {
		if err := os.MkdirAll(m.cfg.ModelCacheDir, 0o755); err != nil {
			return nil, fmt.Errorf("ai: create model cache dir: %w", err)
		}
	}

	baseURL := fmt.Sprintf("http://%s:%d", m.cfg.Host, port)
	cmd := exec.Command(py.Path, "-B", "-m", "uvicorn", "main:app",
		"--host", m.cfg.Host,
		"--port", fmt.Sprintf("%d", port),
		"--log-level", "warning",
	)
	procutil.ConfigureNoWindow(cmd)
	cmd.Dir = m.cfg.SidecarDir
	env := os.Environ()
	if m.cfg.ModelCacheDir != "" {
		env = append(env,
			"HF_HOME="+m.cfg.ModelCacheDir,
			"TORCH_HOME="+m.cfg.ModelCacheDir,
		)
	}
	cmd.Env = env

	m.mu.Lock()
	m.logs.Reset()
	cmd.Stdout = &m.logs
	cmd.Stderr = &m.logs
	exited := make(chan struct{})
	if err := cmd.Start(); err != nil {
		m.mu.Unlock()
		return nil, fmt.Errorf("ai: start sidecar process: %w", err)
	}
	m.cmd = cmd
	m.baseURL = baseURL
	m.exited = exited
	m.exitErr = nil
	client := NewHTTPClient(ClientConfig{
		BaseURL:        baseURL,
		BatchSize:      m.cfg.BatchSize,
		RequestTimeout: m.cfg.RequestTimeout,
	})
	m.client = client
	m.mu.Unlock()

	go func() {
		err := cmd.Wait()
		m.mu.Lock()
		m.exitErr = err
		close(exited)
		m.mu.Unlock()
	}()

	waitCtx, cancel := context.WithTimeout(ctx, m.cfg.StartupTimeout)
	defer cancel()

	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()

	for {
		if _, err := client.Health(waitCtx); err == nil {
			return client, nil
		}
		select {
		case <-exited:
			m.mu.Lock()
			logText := strings.TrimSpace(m.logs.String())
			exitErr := m.exitErr
			m.cmd = nil
			m.client = nil
			m.mu.Unlock()
			return nil, fmt.Errorf("ai: sidecar exited prematurely (%v): %s", exitErr, logText)
		case <-waitCtx.Done():
			_ = m.Stop(context.Background())
			return nil, fmt.Errorf("ai: sidecar failed healthcheck within %s: %w", m.cfg.StartupTimeout, waitCtx.Err())
		case <-ticker.C:
		}
	}
}

// Client returns the active HTTPClient once Start has succeeded.
func (m *SidecarManager) Client() *HTTPClient {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.client
}

// Stop gracefully terminates the managed sidecar process.
func (m *SidecarManager) Stop(ctx context.Context) error {
	m.mu.Lock()
	cmd := m.cmd
	exited := m.exited
	m.cmd = nil
	m.client = nil
	m.mu.Unlock()

	if cmd == nil || cmd.Process == nil {
		return nil
	}

	// Send interrupt first on POSIX; fall back to Kill on Windows or timeout.
	if runtime.GOOS != "windows" {
		_ = cmd.Process.Signal(os.Interrupt)
		select {
		case <-exited:
			return nil
		case <-time.After(3 * time.Second):
		case <-ctx.Done():
		}
	}

	if err := cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return err
	}
	if exited != nil {
		select {
		case <-exited:
		case <-time.After(2 * time.Second):
		}
	}
	return nil
}

func findFreePort(host string) (int, error) {
	ln, err := net.Listen("tcp", host+":0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	addr, ok := ln.Addr().(*net.TCPAddr)
	if !ok {
		return 0, errors.New("unexpected listener address type")
	}
	return addr.Port, nil
}
